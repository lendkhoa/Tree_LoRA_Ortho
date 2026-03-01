import copy
import json
import os
import pickle
import time
import math
import torch
import torch.nn as nn
from tqdm import tqdm
from model.base_model import CL_Base_Model
from utils.Simo_LoRA_tree import KD_LoRA_Tree, LAMBDA_OPL_CANDIDATES
from utils.model.model_utils import TIKTOK
from utils.utils import print_rank_0, to_device, get_all_reduce_mean


# ==============================================================================
# Metric helpers
# ==============================================================================

def compute_acc_bwt(acc_matrix: list[list[float]]) -> tuple[float, float]:
    """
    Compute All Average Accuracy (ACC) and Backward Transfer (BWT).

    acc_matrix[i][j] = accuracy on task j evaluated right after training task i.
    Only rows up to the current task and the diagonal are meaningful.

    ACC = average of the last row (accuracy on all seen tasks after final task).
    BWT = average of (acc_matrix[T-1][j] - acc_matrix[j][j]) for j < T.
          Negative BWT ⟹ forgetting.

    Returns:
        (ACC, BWT) as percentages.
    """
    T = len(acc_matrix)
    if T == 0:
        return 0.0, 0.0

    last_row = acc_matrix[T - 1]  # accuracies after training the last task
    acc = sum(last_row[:T]) / T * 100.0

    if T <= 1:
        bwt = 0.0
    else:
        bwt_sum = sum(
            last_row[j] - acc_matrix[j][j] for j in range(T - 1)
        )
        bwt = bwt_sum / (T - 1) * 100.0

    return acc, bwt


# ==============================================================================
# Tree_LoRA
# ==============================================================================

class Tree_LoRA(CL_Base_Model):
    """
    TreeLoRA continual learning model extended with:
      ① Orthogonal Projection Loss (OPL)
      ② λ_OPL grid search  (λ ∈ {0.1, 0.3, 0.5, 0.7, 1.0})
      ③ Combined loss:  L_total = L_task + λ_OPL·L_OPL + λ_Tree·L_TreeReg
    """

    def __init__(
        self,
        model,
        tokenizer,
        optimizer,
        train_task_list,
        eval_task_list,
        test_task_list,
        args,
        lamda_1: float = 0.5,
        lamda_2: float = 0.0,
    ):
        super().__init__(
            model, tokenizer, optimizer,
            train_task_list, eval_task_list, test_task_list, args
        )
        self.lamda_1 = lamda_1
        self.lamda_2 = lamda_2
        self.tiktok = TIKTOK(args)

        if self.args.local_rank == -1:
            self.device = torch.device("cuda")
        else:
            torch.cuda.set_device(self.args.local_rank)
            self.device = torch.device("cuda", self.args.local_rank)

        num_task = len(self.train_task_list)
        args.num_tasks = num_task
        self.kd_lora_tree = KD_LoRA_Tree(args)

        # ── OPL λ grid-search ─────────────────────────────────────────
        # Set args.lambda_opl to the desired fixed value, OR leave unset to
        # trigger the full grid search via run_lambda_grid_search().
        self.lambda_opl: float = getattr(args, "lambda_opl", 0.5)
        self.kd_lora_tree.lambda_opl = self.lambda_opl

        # Will hold acc_matrix[task_i][task_j] after each eval sweep
        self._acc_matrix: list[list[float]] = []

    # ------------------------------------------------------------------
    # Optional: run full λ grid search BEFORE the main training loop
    # ------------------------------------------------------------------

    def run_lambda_grid_search(
        self,
        eval_fn,          # callable(model, task_id) -> float (accuracy 0-100)
        num_tasks: int,
        epochs: int = 1,
    ):
        """
        Train a single trial epoch for each λ candidate to select best λ_OPL.

        This is a lightweight search: trains for `epochs` epoch(s) per candidate
        on all tasks and records ACC / BWT.

        Args:
            eval_fn:   function(model, task_id) -> accuracy (%).
            num_tasks: total number of tasks.
            epochs:    number of epochs per candidate trial (default 1 for speed).
        """
        print_rank_0(
            "\n" + "=" * 60 +
            "\n  Starting OPL λ Grid Search" +
            "\n  Candidates: " + str(LAMBDA_OPL_CANDIDATES) +
            "\n" + "=" * 60,
            self.args.global_rank,
        )

        for lam in LAMBDA_OPL_CANDIDATES:
            print_rank_0(
                f"\n[Grid Search] ── Trying λ_OPL = {lam} ──",
                self.args.global_rank,
            )
            self.kd_lora_tree.set_grid_search_lambda(lam)

            # Lightweight trial
            trial_acc_matrix: list[list[float]] = []
            for task_id, task in enumerate(self.train_task_list):
                self.train_one_task(task, task_id, epochs=epochs)
                row = [eval_fn(self.model, j) for j in range(task_id + 1)]
                trial_acc_matrix.append(row)

            acc, bwt = compute_acc_bwt(trial_acc_matrix)
            self.kd_lora_tree.record_trial_metrics(lam, acc, bwt)

        best_lam = self.kd_lora_tree.finalize_grid_search()
        self.lambda_opl = best_lam
        self.kd_lora_tree.lambda_opl = best_lam
        print_rank_0(
            f"[Grid Search] λ_OPL set to {best_lam} for main training.",
            self.args.global_rank,
        )

    # ------------------------------------------------------------------
    # Core training loop
    # ------------------------------------------------------------------

    def train_one_task(self, task, task_id, epochs):
        train_dataloader = self.train_task_list[task]
        eval_dataloader = self.eval_task_list[task]

        total_steps = epochs * len(train_dataloader)
        train_dataloader_len = len(train_dataloader)
        progress_bar = tqdm(
            total=total_steps, leave=True, disable=(self.args.global_rank != 0)
        )

        for epoch in range(epochs):
            self.tiktok = TIKTOK(self.args)
            print_rank_0(
                f"Beginning of Epoch {epoch + 1}/{epochs}, "
                f"Total Micro Batches {train_dataloader_len}",
                self.args.global_rank,
            )
            self.model.train()
            self.tiktok.print_time(self.args.global_rank)

            self.kd_lora_tree.new_epoch_init(train_dataloader_len)
            tmp_rounds = -1

            for step, batch in enumerate(train_dataloader):
                tmp_rounds += 1

                if self.args.reg > 0:
                    self.kd_lora_tree.step()

                del batch["sources"]
                batch = to_device(batch, self.device)
                outputs = self.model(**batch, use_cache=False, output_hidden_states=(self.lambda_opl > 0),)
                loss = outputs.loss

                # ── Extract features for OPL ───────────────────────────
                # `outputs.hidden_states` is available when
                # output_hidden_states=True is set in the model config.
                # Fall back gracefully when not available.
                opl_features = None
                opl_labels = None
                if (
                    self.lambda_opl > 0
                    and hasattr(outputs, "hidden_states")
                    and outputs.hidden_states is not None
                ):
                    # Use the last hidden state: mean-pool over sequence → (B, D)
                    last_hidden = outputs.hidden_states[-1]          # (B, S, D)
                    opl_features = last_hidden.mean(dim=1)           # (B, D)
                    # Labels: input_ids shifted (next-token prediction uses
                    # the first token of the shifted labels as a task label proxy).
                    # For classification tasks use the real labels directly.
                    if "labels" in batch:
                        # Take the first non-padding label per sample
                        raw_labels = batch["labels"]                 # (B, S)
                        opl_labels = (raw_labels != -100).float().argmax(dim=1)

                if self.args.reg > 0:
                    self.tiktok.tik()

                    # Collect LoRA 'A' parameter values
                    _grad_current = []
                    for name_, param_ in self.model.named_parameters():
                        if "loranew_A" in name_:
                            _grad_current.append(param_)
                    self.tiktok.tok(
                        "Calculate_Grad_@Task{} Epoch{}".format(task_id, epoch)
                    )

                    self.tiktok.tik()
                    _grad_current = torch.stack(
                        [_grad_current[i].reshape(-1) for i in range(len(_grad_current))],
                        dim=0,
                    )
                    # _grad_current: (lora_depth, dim * rank * para_nums)

                    self.kd_lora_tree.insert_grad(_grad_current)
                    self.tiktok.tok(
                        "Split_Grad_@Task{} Epoch{}".format(task_id, epoch)
                    )

                    if task_id > 0:
                        self.tiktok.tik()
                        prev_id_matrix = self.kd_lora_tree.tree_search(
                            task_id, device=self.device
                        )
                        self.tiktok.tok(
                            "Calculate_Tree_Search_@Task{} Epoch{}".format(task_id, epoch)
                        )

                        self.tiktok.tik()

                        # ── Combined loss ──────────────────────────────────────
                        # L_total = L_task + λ_OPL * L_OPL + λ_Tree * L_TreeReg
                        # ──────────────────────────────────────────────────────
                        total_loss, opl_loss_val, tree_reg_val = (
                            self.kd_lora_tree.get_total_loss(
                                task_loss=loss,
                                features=opl_features,
                                labels=opl_labels,
                                _grad_current=_grad_current,
                                task_id=task_id,
                                prev_id_matrix=prev_id_matrix,
                            )
                        )
                        loss = total_loss
                        self.tiktok.tok(
                            "Calculate_Total_Loss_@Task{} Epoch{}".format(task_id, epoch)
                        )

                        if tmp_rounds % 100 == 0:
                            print_rank_0(
                                "\033[34m(Normal Process) Sim: {};\033[0m".format(
                                    self.kd_lora_tree.sim
                                ),
                                self.args.global_rank,
                            )
                            print_rank_0(
                                "\033[34m(Normal Process) Selected Nums: {};\033[0m".format(
                                    self.kd_lora_tree.num_of_selected[:task_id]
                                ),
                                self.args.global_rank,
                            )
                            print_rank_0(
                                "\033[34m(Normal Process) Prev_id_matrix: {};\033[0m".format(
                                    prev_id_matrix
                                ),
                                self.args.global_rank,
                            )
                            print_rank_0(
                                "\033[34mOPL Loss : {:.6f}  (λ={:.1f})\033[0m".format(
                                    opl_loss_val.item()
                                    if hasattr(opl_loss_val, "item")
                                    else opl_loss_val,
                                    self.kd_lora_tree.active_lambda_opl,
                                ),
                                self.args.global_rank,
                            )
                            print_rank_0(
                                "\033[34mTree Reg Loss: {:.6f}\033[0m".format(
                                    tree_reg_val.item()
                                    if hasattr(tree_reg_val, "item")
                                    else tree_reg_val
                                ),
                                self.args.global_rank,
                            )
                            print_rank_0(
                                "\033[34mTotal Loss   : {:.4f}\033[0m".format(loss.item()),
                                self.args.global_rank,
                            )

                    else:
                        # ── First task: only OPL (no tree reg yet) ─────────────
                        if (
                            self.kd_lora_tree.active_lambda_opl > 0
                            and opl_features is not None
                            and opl_labels is not None
                        ):
                            opl_loss_val = self.kd_lora_tree.get_opl_loss(
                                opl_features, opl_labels
                            )
                            loss = loss + opl_loss_val

                            if tmp_rounds % 100 == 0:
                                print_rank_0(
                                    "\033[34m[Task 0] OPL Loss: {:.6f}  (λ={:.1f})\033[0m".format(
                                        opl_loss_val.item()
                                        if hasattr(opl_loss_val, "item")
                                        else opl_loss_val,
                                        self.kd_lora_tree.active_lambda_opl,
                                    ),
                                    self.args.global_rank,
                                )

                if self.args.global_rank == 0:
                    progress_bar.update(1)
                    description = (
                        f"Epoch {epoch + 1}, Step {step}, Loss: {loss.item():.4f}"
                    )
                    progress_bar.set_description(description, refresh=False)

                self.tiktok.tik()
                self.model.backward(loss)
                self.model.step()
                self.tiktok.tok("backward time")

                if self.args.global_rank == 0:
                    if tmp_rounds % 30 == 0:
                        self.tiktok.print_time()

        # ── Save checkpoint ────────────────────────────────────────────
        if self.args.output_dir is not None:
            print_rank_0("saving the final model ...", self.args.global_rank)

        if self.args.global_rank == 0:
            peft_model_id = os.path.join(self.args.output_dir, str(task_id))
            os.makedirs(peft_model_id, exist_ok=True)
            self.model.save_pretrained(peft_model_id)
            self.tokenizer.save_pretrained(peft_model_id)
            print_rank_0(
                f"Successfully saving the final model to {peft_model_id}",
                self.args.global_rank,
            )

        if self.args.reg > 0:
            self.kd_lora_tree.end_task(task_id=task_id)

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def evaluate_all_tasks(self, eval_fn) -> tuple[float, float]:
        """
        Evaluate on all tasks seen so far and update the internal acc_matrix.

        Args:
            eval_fn: callable(model, task_id) -> accuracy (0–100).

        Returns:
            (ACC, BWT) percentages after current task.
        """
        current_task = len(self._acc_matrix)
        row = [eval_fn(self.model, j) for j in range(current_task + 1)]
        self._acc_matrix.append(row)
        acc, bwt = compute_acc_bwt(self._acc_matrix)

        print_rank_0(
            "\n╔══════════════════════════════════════════════════╗\n"
            "║   Continual Learning Metrics after Task {:>2}       ║\n"
            "╠══════════════════════════════════════════════════╣\n"
            "║   All Average Accuracy (ACC) : {:>8.4f} %       ║\n"
            "║   Backward Transfer   (BWT) : {:>8.4f} %       ║\n"
            "╚══════════════════════════════════════════════════╝".format(
                current_task, acc, bwt
            ),
            self.args.global_rank,
        )
        return acc, bwt

    # ------------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------------

    def save_model(self, round):
        if self.args.output_dir is not None:
            print_rank_0("saving the final model ...", self.args.global_rank)

        if self.args.global_rank == 0:
            peft_model_id = os.path.join(self.args.output_dir, str(round))
            os.makedirs(peft_model_id, exist_ok=True)
            self.model.save_pretrained(peft_model_id)
            self.tokenizer.save_pretrained(peft_model_id)

            adapter_config_path = os.path.join(peft_model_id, "adapter_config.json")
            with open(adapter_config_path, "r") as f:
                adapter_config = json.load(f)
            adapter_config["r_sum"] = 0   # compatibility with O_LoRA
            with open(adapter_config_path, "w") as f:
                json.dump(adapter_config, f)

            print_rank_0(
                f"Successfully saving the final model to {peft_model_id}",
                self.args.global_rank,
            )


# ==============================================================================
# Usage example (pseudo-code, not executed)
# ==============================================================================
# ──────────────────────────────────────────────────────────────────────────────
# Option A  –  Automatic λ grid search then full training:
# ──────────────────────────────────────────────────────────────────────────────
#
#   treelora = Tree_LoRA(model, tokenizer, optimizer, ...)
#
#   # 1) Grid search (1 epoch per candidate to keep it fast)
#   treelora.run_lambda_grid_search(eval_fn=my_eval_fn, num_tasks=5, epochs=1)
#
#   # 2) Full training with the best λ automatically set
#   for task_id, task in enumerate(treelora.train_task_list):
#       treelora.train_one_task(task, task_id, epochs=5)
#       acc, bwt = treelora.evaluate_all_tasks(eval_fn=my_eval_fn)
#
# ──────────────────────────────────────────────────────────────────────────────
# Option B  –  Fixed λ (skip grid search):
# ──────────────────────────────────────────────────────────────────────────────
#
#   args.lambda_opl = 0.5          # set directly in args
#   treelora = Tree_LoRA(model, tokenizer, optimizer, ...)
#
#   for task_id, task in enumerate(treelora.train_task_list):
#       treelora.train_one_task(task, task_id, epochs=5)
#       acc, bwt = treelora.evaluate_all_tasks(eval_fn=my_eval_fn)