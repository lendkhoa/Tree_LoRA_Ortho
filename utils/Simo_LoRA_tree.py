import copy
import math
import torch
from utils.utils import print_rank_0


# ==============================================================================
# Orthogonal Projection Loss (OPL)
# ==============================================================================

def compute_opl_loss(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Compute Orthogonal Projection Loss (OPL).

    Encourages intra-class feature vectors to align (cosine sim → +1)
    and inter-class feature vectors to be orthogonal (cosine sim → 0).

    Args:
        features: (B, D) – L2-normalized feature embeddings.
        labels:   (B,)  – integer class labels.

    Returns:
        Scalar OPL loss.
    """
    # L2-normalize just in case
    features = torch.nn.functional.normalize(features, p=2, dim=1)

    # Cosine similarity matrix  (B, B)
    sim_matrix = torch.mm(features, features.t())

    # Boolean mask: same class = True
    labels = labels.view(-1, 1)
    same_class_mask = labels.eq(labels.t())            # (B, B) bool
    diff_class_mask = ~same_class_mask

    # Remove diagonal (self-similarity)
    eye = torch.eye(features.size(0), dtype=torch.bool, device=features.device)
    same_class_mask = same_class_mask & ~eye
    diff_class_mask = diff_class_mask & ~eye

    # Intra-class: maximise similarity  →  minimise (1 - sim)
    if same_class_mask.any():
        intra_loss = (1.0 - sim_matrix[same_class_mask]).mean()
    else:
        intra_loss = torch.tensor(0.0, device=features.device)

    # Inter-class: push toward orthogonality  →  minimise sim²
    if diff_class_mask.any():
        inter_loss = sim_matrix[diff_class_mask].pow(2).mean()
    else:
        inter_loss = torch.tensor(0.0, device=features.device)

    return intra_loss + inter_loss


# ==============================================================================
# Grid Search Utility
# ==============================================================================

LAMBDA_OPL_CANDIDATES = [0.1, 0.3, 0.5, 0.7, 1.0]


def run_opl_lambda_grid_search(acc_per_lambda: dict, bwt_per_lambda: dict):
    """
    Print grid-search results and return the best λ_OPL.

    Selection criterion:
      - Primary  : highest ACC
      - Secondary: lowest BWT (tie-break)

    Args:
        acc_per_lambda: {lambda_val -> ACC}
        bwt_per_lambda: {lambda_val -> BWT}

    Returns:
        best_lambda (float)
    """
    print("\n" + "=" * 60)
    print("  OPL λ Grid-Search Results")
    print("=" * 60)
    print(f"  {'λ_OPL':>8}  {'ACC (↑)':>12}  {'BWT (↓)':>12}")
    print("  " + "-" * 36)

    best_lambda = None
    best_acc = -float("inf")
    best_bwt = float("inf")

    for lam in LAMBDA_OPL_CANDIDATES:
        acc = acc_per_lambda.get(lam, float("nan"))
        bwt = bwt_per_lambda.get(lam, float("nan"))
        marker = ""
        if acc > best_acc or (acc == best_acc and bwt < best_bwt):
            best_acc = acc
            best_bwt = bwt
            best_lambda = lam
            marker = "  ← best so far"
        print(f"  {lam:>8.1f}  {acc:>11.4f}%  {bwt:>11.4f}%{marker}")

    print("=" * 60)
    print(f"  ✔  Best λ_OPL = {best_lambda}  (ACC={best_acc:.4f}%, BWT={best_bwt:.4f}%)")
    print("  ℹ  Reference: λ=0.1 for ViT / CIFAR-100; λ=0.5 for LLM / TRACE")
    print("=" * 60 + "\n")
    return best_lambda


# ==============================================================================
# KDTreeNode
# ==============================================================================

class KDTreeNode:
    def __init__(self, task_indices, depth, grads_tensor, lora_depth):
        """
        :param depth: current depth
        :param grads_tensor: (num_tasks, lora_depth, feature_dim)
        """
        self.task_indices = task_indices
        self.depth = depth
        self.left = None
        self.right = None
        self.is_leaf = False
        self.lora_depth = lora_depth
        self.mean_vector = None
        self.median_similarity = None

        self.build_node(grads_tensor)

    def build_node(self, grads_tensor):
        if self.depth >= self.lora_depth or len(self.task_indices) <= 1:
            self.is_leaf = True
            return

        current_grads = grads_tensor[self.task_indices, self.depth, :]  # (N, D)
        self.mean_vector = current_grads.mean(dim=0)                    # (D,)
        similarities = torch.mv(current_grads, self.mean_vector)        # (N,)
        self.median_similarity = torch.median(similarities).item()

        left_indices = [
            self.task_indices[i]
            for i in range(len(self.task_indices))
            if similarities[i].item() >= self.median_similarity
        ]
        right_indices = [
            self.task_indices[i]
            for i in range(len(self.task_indices))
            if similarities[i].item() < self.median_similarity
        ]

        if len(left_indices) == 0 or len(right_indices) == 0:
            median = len(self.task_indices) // 2
            left_indices = self.task_indices[:median]
            right_indices = self.task_indices[median:]

        self.left = KDTreeNode(left_indices, self.depth + 1, grads_tensor, self.lora_depth)
        self.right = KDTreeNode(right_indices, self.depth + 1, grads_tensor, self.lora_depth)

    def __str__(self, level=0):
        indent = "  " * level
        if self.is_leaf:
            return f"{indent}Leaf(depth={self.depth}, tasks={self.task_indices})\n"
        mean_list = self.mean_vector[:2].tolist()
        mean_str = ", ".join([f"{x:.4f}" for x in mean_list])
        result = (
            f"{indent}Node(depth={self.depth}, tasks={self.task_indices}, "
            f"mean_vector=[{mean_str}, ...], median_similarity={self.median_similarity:.4f})\n"
        )
        if self.left:
            result += self.left.__str__(level + 1)
        if self.right:
            result += self.right.__str__(level + 1)
        return result


# ==============================================================================
# Tree Reg Loss
# ==============================================================================

def tree_lora_loss(current_grad, all_grad, task_id, prev_id_matrix, multiple_module=True):
    """Gradient similarity regularisation (TreeLoRA)."""
    reg_loss = None
    if multiple_module:
        for depth_id, prev_task_id in enumerate(prev_id_matrix):
            term = -(current_grad[depth_id] * all_grad[prev_task_id][depth_id]).sum()
            reg_loss = term if reg_loss is None else reg_loss + term
    else:
        prev_id = prev_id_matrix[0]
        reg_loss = -(current_grad.reshape(-1) * all_grad[prev_id].reshape(-1)).sum()
    return reg_loss


# ==============================================================================
# KD_LoRA_Tree (main class)
# ==============================================================================

class KD_LoRA_Tree:
    """
    Extended KD-LoRA Tree with:
      - Orthogonal Projection Loss (OPL) support
      - λ_OPL grid-search utilities
      - Combined loss:  L_total = L_task + λ_OPL * L_OPL + λ_Tree * L_TreeReg
    """

    def __init__(self, args):
        self.root = None
        self.mask = None
        self.mask_tensor = None
        self.last_task_id = -1
        self.args = args
        self.all_grad_device = None
        self.all_accumulate_grads = [None] * self.args.num_tasks

        self.num_of_selected = None
        self.kd_tree_root = None
        self.current_grad = None
        self.sim = None

        # ── OPL grid-search state ──────────────────────────────────────────
        self.lambda_opl: float = getattr(args, "lambda_opl", 0.5)
        self._opl_acc_per_lambda: dict = {}   # filled by caller during grid search
        self._opl_bwt_per_lambda: dict = {}
        self._grid_search_mode: bool = False
        self._grid_search_lambda: float = self.lambda_opl

    # ------------------------------------------------------------------
    # Grid-search API
    # ------------------------------------------------------------------

    def set_grid_search_lambda(self, lam: float):
        """Switch to a candidate λ_OPL for the current trial."""
        self._grid_search_mode = True
        self._grid_search_lambda = lam
        self._active_lambda_opl = lam

    def record_trial_metrics(self, lam: float, acc: float, bwt: float):
        """Record ACC / BWT for a completed λ trial."""
        self._opl_acc_per_lambda[lam] = acc
        self._opl_bwt_per_lambda[lam] = bwt
        print(
            f"\n[OPL Grid Search] λ={lam:.1f}  →  ACC={acc:.4f}%  |  BWT={bwt:.4f}%"
        )

    def finalize_grid_search(self) -> float:
        """Print summary table and return best λ_OPL."""
        best = run_opl_lambda_grid_search(
            self._opl_acc_per_lambda, self._opl_bwt_per_lambda
        )
        self.lambda_opl = best
        self._grid_search_mode = False
        return best

    @property
    def active_lambda_opl(self) -> float:
        return self._grid_search_lambda if self._grid_search_mode else self.lambda_opl

    # ------------------------------------------------------------------
    # Epoch / Task lifecycle
    # ------------------------------------------------------------------

    def new_epoch_init(self, train_dataloader_len):
        self.current_grad = None
        self.all_grad = None
        self.num_of_selected = None
        self.tmp_rounds = -1
        self.total_rounds = train_dataloader_len
        self.sim = None

    def end_task(self, task_id):
        if self.args.reg > 0:
            self.all_accumulate_grads[task_id] = self.current_grad

        lora_depth = self.current_grad.shape[0]

        print(f"Updating the KD Tree with task {task_id}...")
        print_rank_0(f"\nUpdating the KD Tree with task {task_id}...", self.args.global_rank)

        valid_grads = self.all_accumulate_grads[: task_id + 1]
        valid_grads = [g for g in valid_grads if g is not None]

        if not valid_grads:
            print("No gradients to build the tree.")
            return

        grads_tensor = copy.deepcopy(torch.stack(valid_grads))

        # Difference encoding (KD-Tree splitting criterion)
        for i in range(grads_tensor.shape[0] - 1, 0, -1):
            grads_tensor[i] = grads_tensor[i] - grads_tensor[i - 1]

        task_ids = [
            i
            for i, g in enumerate(self.all_accumulate_grads[: task_id + 1])
            if g is not None
        ]

        self.kd_tree_root = KDTreeNode(
            task_indices=task_ids,
            depth=0,
            grads_tensor=grads_tensor,
            lora_depth=lora_depth,
        )

        print_rank_0("KD Tree updated successfully.", self.args.global_rank)
        print_rank_0(self.kd_tree_root, self.args.global_rank)

    # ------------------------------------------------------------------
    # Step / Gradient helpers
    # ------------------------------------------------------------------

    def step(self):
        self.tmp_rounds += 1
        self.tmp_reg = self.args.reg * self.tmp_rounds / self.total_rounds

    def insert_grad(self, _grad_current):
        for _ in range(len(_grad_current)):
            if self.current_grad is None:
                self.current_grad = _grad_current.detach() * 1.0 / self.total_rounds
            else:
                self.current_grad += _grad_current.detach() * (1.0 / self.total_rounds)

    def get_mask(self, class_mask, task_id, args, logits):
        if self.mask is None or task_id != self.last_task_id:
            self.last_task_id = task_id
            self.mask = class_mask[task_id]
            self.mask_tensor = torch.full(
                (args.nb_classes,), False, dtype=torch.bool, device=logits.device
            )
            self.mask_tensor[self.mask] = True

    # ------------------------------------------------------------------
    # Tree Search
    # ------------------------------------------------------------------

    def tree_search(self, task_id, device):
        cosine_sim = False

        if self.all_grad is None:
            self.all_grad = torch.stack(
                self.all_accumulate_grads[:task_id], dim=0
            ).to(device, non_blocking=True)
            self.all_grad_device = self.all_grad

            if cosine_sim:
                self.all_grad = self.all_grad / (
                    torch.norm(self.all_grad, dim=2).mean(dim=0) + 1e-5
                ).unsqueeze(0).unsqueeze(2)

            if self.sim is None:
                self.sim = torch.zeros(
                    (task_id, self.all_grad.shape[1]), device=device
                )
                self.num_of_selected = torch.zeros(
                    self.args.num_tasks, self.all_grad.shape[1]
                ).to(device, non_blocking=True)

        sim = self.sim.clone()
        valid_mask = self.num_of_selected[:task_id, :] > 0
        sim[valid_mask] = sim[valid_mask] / self.num_of_selected[:task_id, :][valid_mask]

        if cosine_sim:
            if self.num_of_selected is not None:
                sim += (
                    1.0
                    / torch.sqrt(2 * self.num_of_selected[:task_id, :] + 1e-5)
                    * math.sqrt(
                        math.log(
                            2
                            * self.total_rounds
                            * (self.tmp_rounds + 1)
                            * (self.tmp_rounds + 2)
                        )
                    )
                )
        else:
            if self.num_of_selected is not None:
                sim -= (
                    1.0
                    / torch.sqrt(2 * self.num_of_selected[:task_id, :] + 1e-5)
                    * math.sqrt(
                        math.log(
                            2
                            * self.total_rounds
                            * (self.tmp_rounds + 1)
                            * (self.tmp_rounds + 2)
                        )
                    )
                )
            sim = -sim

        sim += torch.min(sim)

        # KD-Tree guided sampling
        first_idx = torch.multinomial(
            torch.softmax(torch.sum(sim, dim=1), dim=0),
            num_samples=1,
            replacement=True,
        ).item()
        similarity = 1.0
        if self.kd_tree_root is not None and self.kd_tree_root.left is not None:
            if first_idx in self.kd_tree_root.left.task_indices:
                similarity = (
                    self.kd_tree_root.left.median_similarity
                    if self.kd_tree_root.left.median_similarity is not None
                    else 1.0
                )
                sim[self.kd_tree_root.left.task_indices] *= min(similarity, 1.5)
            else:
                similarity = (
                    self.kd_tree_root.right.median_similarity
                    if self.kd_tree_root.right.median_similarity is not None
                    else 1.0
                )
                sim[self.kd_tree_root.right.task_indices] *= min(similarity, 1.5)

        if self.tmp_rounds % 100 == 0:
            print_rank_0(
                "\033[34m****first idx: {}, similarity: {}\033[0m".format(
                    first_idx, similarity
                ),
                self.args.global_rank,
            )

        sim = sim / (torch.max(sim) - torch.min(sim) + 1e-5)
        sim[task_id:, :] = -torch.inf
        sim_normalized = torch.softmax(sim, dim=0)

        prev_id_matrix = torch.multinomial(
            sim_normalized.T, num_samples=1, replacement=True
        ).reshape(-1)

        self.num_of_selected[prev_id_matrix, torch.arange(sim.shape[1])] += 1
        self.update_similarity(prev_id_matrix, device)
        return prev_id_matrix

    # ------------------------------------------------------------------
    # Loss computation  (NEW: combined formula)
    # ------------------------------------------------------------------

    def get_loss(self, _grad_current, loss, task_id, prev_id_matrix):
        """Compute λ_Tree * L_TreeReg (caller adds L_task and L_OPL separately)."""
        reg_loss = tree_lora_loss(
            _grad_current, self.all_grad_device, task_id, prev_id_matrix
        )
        # Scale to same magnitude as task loss, then apply schedule
        reg_loss = (
            reg_loss / (reg_loss.detach().clone() + 1e-5)
            * loss.detach().clone()
            * self.tmp_reg
        )
        return reg_loss

    def get_opl_loss(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute λ_OPL * L_OPL.

        Args:
            features: (B, D) raw (or projected) feature embeddings.
            labels:   (B,)  integer class labels.

        Returns:
            Weighted OPL loss scalar.
        """
        opl = compute_opl_loss(features, labels)
        return self.active_lambda_opl * opl

    def get_total_loss(
        self,
        task_loss: torch.Tensor,
        features: torch.Tensor,
        labels: torch.Tensor,
        _grad_current: torch.Tensor,
        task_id: int,
        prev_id_matrix: torch.Tensor,
    ) -> torch.Tensor:
        """
        Full combined loss:
            L_total = L_task  +  λ_OPL * L_OPL  +  λ_Tree * L_TreeReg

        Args:
            task_loss:      standard cross-entropy / LM loss.
            features:       (B, D) embeddings for OPL (e.g. hidden states before head).
            labels:         (B,)   class labels for OPL.
            _grad_current:  LoRA gradient tensor for tree regularisation.
            task_id:        index of current task.
            prev_id_matrix: sampled ancestor task IDs from tree_search().

        Returns:
            Scalar combined loss.
        """
        total = task_loss

        # ── OPL term ──────────────────────────────────────────────────
        if self.active_lambda_opl > 0 and features is not None and labels is not None:
            opl_loss = self.get_opl_loss(features, labels)
            total = total + opl_loss
        else:
            opl_loss = torch.tensor(0.0)

        # ── Tree regularisation term ───────────────────────────────────
        if task_id > 0 and self.args.reg > 0:
            tree_reg = self.get_loss(_grad_current, task_loss, task_id, prev_id_matrix)
            total = total - tree_reg   # note: get_loss returns negative similarity
        else:
            tree_reg = torch.tensor(0.0)

        return total, opl_loss, tree_reg

    # ------------------------------------------------------------------
    # Similarity updates
    # ------------------------------------------------------------------

    def update_similarity(self, prev_id_matrix, device):
        if self.sim is None:
            return
        for depth_idx, prev_id in enumerate(prev_id_matrix):
            self.sim[prev_id, depth_idx] -= torch.sum(
                torch.abs(
                    self.current_grad[depth_idx] - self.all_grad[prev_id, depth_idx]
                )
            ).item()