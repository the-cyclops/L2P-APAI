import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import transforms
from avalanche.training.templates import SupervisedTemplate
import random
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import Counter

def get_co2l_train_transform():
    """
    Returns the training transform for the Co2L samples .
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.Lambda(lambda x: transforms.ToTensor()(x) if not isinstance(x, torch.Tensor) else x),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

def get_co2l_eval_transform():
    """
    Returns the evaluation transform for the Co2L samples.
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: transforms.ToTensor()(x) if not isinstance(x, torch.Tensor) else x),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

def extract_raw_samples(avalanche_dataset):
    """ Extracts a list of (img, label) tuples from the current experience. """
    samples = []
    for i in range(len(avalanche_dataset)):
        item = avalanche_dataset[i]
        img, label = item[0], int(item[1])
        samples.append((img, label))
    return samples

class Co2LDataset(Dataset):
    """
    Custom Dataset for Co2L that returns two augmented views of the same image along with its label.
    """
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]

        v1 = self.transform(img) # $v_{2i-1} = h(x_i)$
        v2 = self.transform(img) # $v_{2i} = h^*(x_i)$
        views = torch.stack([v1, v2], dim=0)

        return views, label, 0

def build_co2l_dataloader(exp_dataset, buffer_samples, transform, batch_size=32, num_workers=0, shuffle=True):
    """
    Builds a DataLoader for Co2L that combines the current experience samples with the buffer samples.
    """
    current_samples = extract_raw_samples(exp_dataset)
    combined_samples = current_samples + buffer_samples
    dataset = Co2LDataset(combined_samples, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True  # Remove the last batch if it's smaller than batch_size to ensure consistent batch sizes for contrastive loss
    )

class Co2LModel(nn.Module):
    def __init__(self, vit_name="vit_base_patch16_224", feat_dim=128, pretrained=True):
        super().__init__()
        # num_classes=0 returns the embedding vector directly
        self.encoder = timm.create_model(vit_name, pretrained=pretrained, num_classes=0)
        embed_dim = self.encoder.num_features

        # Projection MLP with 2 layer
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, feat_dim)
        )

    def forward(self, x, return_feat=False):
        h = self.encoder(x)
        if return_feat:
            return h
        z = F.normalize(self.projector(h), dim=1)
        return z

class AsymmetricSupConLoss(nn.Module):
    r"""
    Asymmetric Supervised Contrastive Loss for Co2L.

    Modified version of the Supervised Contrastive Loss that only computes the loss for anchors belonging to the current task.
    $$
        \mathcal{L}_{\text{asym}}^{\text{sup}} = \sum_{i \in S} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{k \neq i} \exp(z_i \cdot z_k / \tau)}
    $$
    where
    $S$ is the set of indices of samples from the current task, and $P(i)$ is the set of indices of positive samples
    for anchor $i$ ($y_i = y_p$ and $i \neq p$).
    """
    def __init__(self, temperature=0.5):
        super().__init__()
        self.tau = temperature # Temperature hyperparameter for SupCon loss $\tau$

    def forward(self, features, labels, current_task_mask):
        """
        features: [2N, D]
        labels: [2N]
        current_task_mask: [2N] Bool
        where N samples, D feature dimension
        """
        device = features.device
        batch_size = features.shape[0]

        # Similarity Vector and Martix:

        # $$ s_{i,j} = \frac{\mathbf{x}_i \cdot \mathbf{z}_j}{\tau} \quad \mathbf{s} = [s_{i,1}, s_{i,2}, ..., s_{i,2N}] \quad \mathbf{S} = \mathbf{s} \cdot \mathbf{s}^T $$

        sim_matrix = torch.matmul(features, features.T) / self.tau

        # Max trick for numerical stability
        logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()

        # Inverted Identity Matrix to mask out the diagonal ($$i \neq j$$)
        # $$ \mathbf{M}_{\text{diag}} = \text{NOT}(\mathbf{I}  ) $$
        # Since the similarity of a sample with itself is trivial and should not be included in the denominator.
        logits_mask = ~torch.eye(batch_size, dtype=torch.bool, device=device)


        # Softmax on denominator

        # $$ \exp(\mathbf{S}) \cdot  \mathbf{M}_{\text{diag}} = \sum_{k \neq i} \exp(z_i \cdot z_k / \tau)$$

        exp_logits = torch.exp(logits) * logits_mask

        # Log-Probabilities for each anchor

        # $$\log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{k \neq i} \exp(z_i \cdot z_k / \tau)}$$

        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)


        # Mask out also the samples that have different labels in order to keep the positives only ($$y_i = y_p$$)
        # contiguous is used to ensure that the tensor is stored in a contiguous chunk of memory
        # view on contiguous can reshape [2N] to [2N, 1] without copying the data
        labels = labels.contiguous().view(-1, 1)
        pos_mask = torch.eq(labels, labels.T).to(device) & logits_mask

        # Mean log-probabilities for positive samples for each anchor

        # $$\frac{1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{k \neq i} \exp(z_i \cdot z_k / \tau)}$$

        pos_per_sample = pos_mask.sum(dim=1) # $$|P(i)|$$
        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / torch.clamp(pos_per_sample, min=1.0)

        # Asymmetric loss: compute the loss only for anchors of the current task ($i \in S$)
        valid_anchors = current_task_mask & (pos_per_sample > 0)
        if valid_anchors.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)


        # $$ \sum_{i \in S} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{k \neq i} \exp(z_i \cdot z_k / \tau)}$$

        loss = -mean_log_prob_pos[valid_anchors].mean() # mean is mandatory but its not included in the paper due to notational reasons
        return loss


class IRDLoss(nn.Module):
    r"""
    Instance-wise Relation Distillation Loss for Co2L.
    $$
    \mathcal{L}_{\text{IRD}}=\sum_{i=1}^2N -\mathbf{p}(\mathbf{x}_i,\psi^*,\kappa^*)
    \cdot \log \mathbf{p}(\mathbf{x}_i,\psi,\kappa)
    $$
    where $\mathbf{p}$ is the instance-wise similarity vector build like:
    $$
    \mathbf{p}(\mathbf{x}_i,\psi,\kappa) = [p_{i,1}, p_{i,2}, ..., p_{i,2N}] \quad \text{with} \quad
    p_{i,j} = \frac{\exp(z_i \cdot z_j / \kappa)}{\sum_{k \neq i} \exp(z_i \cdot z_k / \kappa)}
    $$
    where the reppresentation $z_i$ is computed by the current model $\psi$ and
    $\kappa$ is the temperature hyperparameter, considering the past versions ($\psi^*$ and $\kappa^*$) as the teacher.
    """
    def __init__(self, current_temp=0.2, past_temp=0.01):
        """
        current_temp: temperature hyperparameter for the current model $\kappa$
        past_temp: temperature hyperparameter for the past model $\kappa^*$
        """
        super().__init__()
        self.kappa = current_temp
        self.kappa_star = past_temp

    def forward(self, curr_features, past_features):
        """
        curr_features: [2N, D] from the current model $\psi$
        past_features: [2N, D] from the past model $\psi^*$ (stop-gradient)
        """
        device = curr_features.device
        batch_size = curr_features.shape[0]

        # Mask to remove the diagonal elements (i != j)
        # $\mathbf{M}_{\text{diag}} = \text{NOT}(\mathbf{I})$
        # Since the ISV of the same sample results in a trivial similarity of 1.
        mask = ~torch.eye(batch_size, dtype=torch.bool, device=device)

        # ISVs are stored in a matrix form
        # $\mathbf{p} = [\mathbf{p}(\mathbf{x}_1,\psi,\kappa), \mathbf{p}(\mathbf{x}_2,\psi,\kappa), ..., \mathbf{p}(\mathbf{x}_{2N},\psi,\kappa)]^T$
        # $\mathbf{S} = \mathbf{p} \cdot \mathbf{p}^T$ is the similarity matrix between the ISVs of the current and past models.

        # Current ISV $$ \log \mathbf{p}(\mathbf{x}_i,\psi,\kappa) = [\dots,\text{softmax}((x_i \cdot x_j) / \kappa),\dots] $$
        curr_sim = torch.matmul(curr_features, curr_features.T)[mask].view(batch_size, -1) / self.kappa
        curr_log_prob = F.log_softmax(curr_sim, dim=1)

        # Past ISV $$ \mathbf{p}(\mathbf{x}_i,\psi^*,\kappa^*) $$$
        with torch.no_grad():
            past_sim = torch.matmul(past_features, past_features.T)[mask].view(batch_size, -1) / self.kappa_star
            past_prob = F.softmax(past_sim, dim=1)

        # Cross-entropy tra le due distribuzioni di relazione

        # $$ \sum_{i=1}^{2N} \mathbf{p}(\mathbf{x}_i,\psi^*,\kappa^*) \cdot \log \mathbf{p}(\mathbf{x}_i,\psi,\kappa) $$

        loss = -(past_prob * curr_log_prob).sum(dim=1).mean() # mean is mandatory but its not included in the paper due to notational reasons
        return loss


class BalancedMemoryBuffer:
    """ The Buffer keeps an equal number of samples per class seen so far."""
    def __init__(self, mem_size):
        self.mem_size = mem_size
        self.data_by_class = {}  # {class_id: [(img_pil_or_tensor, label), ...]}

    def update(self, new_samples):
        for img, label in new_samples:
            lbl = int(label)
            if lbl not in self.data_by_class:
                self.data_by_class[lbl] = []
            self.data_by_class[lbl].append((img, lbl))

        num_classes = len(self.data_by_class)
        samples_per_class = self.mem_size // num_classes

        for lbl in self.data_by_class:
            if len(self.data_by_class[lbl]) > samples_per_class:
                self.data_by_class[lbl] = random.sample(self.data_by_class[lbl], samples_per_class)

    def get_all(self):
        all_samples = []
        for samples in self.data_by_class.values():
            all_samples.extend(samples)
        return all_samples

class Co2LStrategy(SupervisedTemplate):
    """
    Co2L Strategy for continual learning with contrastive representation learning and instance-wise relation distillation.

    train loop ->
        train_exp  # for each experience
            adapt_train_dataset
            train_dataset_adaptation
            make_train_dataloader
            train_epoch  # for each epoch
                # forward
                # backward
                # model update


    eval loop ->
        eval_exp  # for each experience
            adapt_eval_dataset
            eval_dataset_adaptation
            make_eval_dataloader
            eval_epoch  # for each epoch
                # forward

    """
    def __init__(
        self,
        model,
        optimizer,
        train_mb_size=32,
        train_epochs=5,
        eval_mb_size=64,
        mem_size=1000,
        num_classes=100,
        tau=0.5,
        kappa=0.2,
        kappa_star=0.01,
        lambda_ird=1.0,
        linear_epochs=50,
        linear_lr=0.1,
        device="cuda",
        evaluator=None,
        **kwargs
    ):
        super().__init__(
            model=model,
            optimizer=optimizer,
            criterion=nn.CrossEntropyLoss(), # Potential fallback in eval mode
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            evaluator=evaluator,
            **kwargs
        )

        self.buffer = BalancedMemoryBuffer(mem_size=mem_size)
        self.supcon_loss = AsymmetricSupConLoss(temperature=tau)
        self.ird_loss = IRDLoss(current_temp=kappa, past_temp=kappa_star)
        self.lambda_ird = lambda_ird # distillation power $\lambda$

        self.past_model = None
        self.current_task_classes = set()

        # Linear classifier for evaluation
        embed_dim = self.model.encoder.num_features
        self.linear_head = nn.Linear(embed_dim, num_classes).to(self.device)
        self.linear_epochs = linear_epochs
        self.linear_lr = linear_lr

        if self.evaluator is not None and hasattr(self.evaluator, "metrics"):
            self.evaluator.metrics = [
                m for m in self.evaluator.metrics
                if not (
                    getattr(m, "_mode", None) == "train"
                    and "Acc" in type(m).__name__
                )
            ]

    def _train_linear_classifier(self):
        """
        Train the linear classifier on the frozen features using the samples from the last task + buffer
        with class-balanced sampling.

        Section 5.1 - Evaluation Protocol of the Co2L paper.
        """
        eval_tf = get_co2l_eval_transform()
        current_samples = extract_raw_samples(self.experience.dataset)
        all_samples = current_samples + self.buffer.get_all()

        # Feature extraction is done in batches to avoid memory issues, and the features are stored in a list.
        self.model.eval()
        feats_list, labels_list = [], []

        with torch.no_grad():
            batch_imgs, batch_lbls = [], []
            for img, lbl in all_samples:
                batch_imgs.append(eval_tf(img))
                batch_lbls.append(lbl)
                if len(batch_imgs) == self.eval_mb_size:
                    x = torch.stack(batch_imgs).to(self.device)
                    feats_list.append(self.model(x, return_feat=True).cpu())
                    labels_list.append(torch.tensor(batch_lbls, dtype=torch.long))
                    batch_imgs, batch_lbls = [], []

            if batch_imgs:
                x = torch.stack(batch_imgs).to(self.device)
                feats_list.append(self.model(x, return_feat=True).cpu())
                labels_list.append(torch.tensor(batch_lbls, dtype=torch.long))

        all_feats = torch.cat(feats_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)

        # The WeightedRandomSampler is used to sample from the dataset with replacement,
        class_counts = Counter(all_labels.tolist())
        sample_weights = [1.0 / class_counts[int(lbl)] for lbl in all_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

        feat_dataset = torch.utils.data.TensorDataset(all_feats, all_labels)
        feat_loader = DataLoader(feat_dataset, batch_size=256, sampler=sampler)

        # Reset e training of the linear head to ensure that it starts from scratch for each evaluation.
        embed_dim = self.model.encoder.num_features
        num_classes = self.linear_head.out_features
        self.linear_head = nn.Linear(embed_dim, num_classes).to(self.device)

        lin_opt = torch.optim.SGD(self.linear_head.parameters(), lr=self.linear_lr, momentum=0.9)
        lin_crit = nn.CrossEntropyLoss()

        self.linear_head.train()
        for _ in range(self.linear_epochs):
            for f_batch, y_batch in feat_loader:
                f_batch, y_batch = f_batch.to(self.device), y_batch.to(self.device)
                lin_opt.zero_grad()
                loss = lin_crit(self.linear_head(f_batch), y_batch)
                loss.backward()
                lin_opt.step()

        self.linear_head.eval()

    def make_train_dataloader(self, num_workers=0, shuffle=True, **kwargs):
        # Build a dataloader that samples from set of {((v1, v2), y, t)}
        # where v1, v2 are two augmented views of the same image, y is the label, and t is the task label.
        self.dataloader = build_co2l_dataloader(
            self.experience.dataset,
            self.buffer.get_all(),
            transform=get_co2l_train_transform(),
            batch_size=self.train_mb_size,
            num_workers=num_workers,
            shuffle=shuffle
        )

    def eval_dataset_adaptation(self, **kwargs):
        super().eval_dataset_adaptation(**kwargs)
        self.adapted_dataset = self.adapted_dataset.replace_current_transform_group(
            get_co2l_eval_transform()
        )

    def criterion(self):
        """
        Co2L Loss function that combines the asymmetric SupCon loss and the IRD loss.
        SupCon is used for learning the representation, while IRD is used to maintain consistency with the past model.

        Page 4 Section 4 of the Co2L paper.
        """

        if not self.is_training:
            # Eval mode: use standard CrossEntropy on the logits from the linear head
            return self._criterion(self.mb_output, self.mb_y)

        labels = torch.cat([self.mb_y, self.mb_y], dim=0).to(self.device)
        current_mask = torch.tensor(
            [int(y) in self.current_task_classes for y in labels],
            dtype=torch.bool,
            device=self.device
        )

        # Training mode: compute the asymmetric SupCon loss
        # $ \mathcal{L} \leftarrow \mathcal{L}_{\text{asym}}^{\text{sup}} $
        loss = self.supcon_loss(self.mb_output, labels, current_mask)

        # Combine with the IRD loss if a past model exists
        # $\mathcal{L} \leftarrow \mathcal{L} + \lambda \mathcal{L}_{\text{IRD}}$ if t > 1
        if self.past_model is not None:
            images = torch.cat([self.mb_x[:, 0], self.mb_x[:, 1]], dim=0).to(self.device)
            with torch.no_grad():
                past_feats = self.past_model(images)
            loss = loss + self.lambda_ird * self.ird_loss(self.mb_output, past_feats)

        return loss

    def forward(self):
        if self.is_training:
            images = torch.cat([self.mb_x[:, 0], self.mb_x[:, 1]], dim=0).to(self.device)
            return self.model(images)
        else:
            # Return the logits from the linear classifier for evaluation
            with torch.no_grad():
                feats = self.model(self.mb_x, return_feat=True)
                return self.linear_head(feats)

    def _before_training_exp(self, **kwargs):
        super()._before_training_exp(**kwargs)
        # Save the classes of the current task for the asymmetric SupCon mask
        self.current_task_classes = set(self.experience.classes_in_this_experience)

    def _after_training_exp(self, **kwargs):
        super()._after_training_exp(**kwargs)
        # Save a copy of the current model as the past model for the next experience
        self.past_model = copy.deepcopy(self.model).eval()
        for p in self.past_model.parameters():
            p.requires_grad = False

        # Retrain the linear classifier on all seen data for evaluation
        self._train_linear_classifier()

        # Update the buffer with samples from the current experience
        self.buffer.update(extract_raw_samples(self.experience.dataset))

