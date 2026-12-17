import torch
from src.data.synthetic_task import GenerateTask
from ..utils import make_gen, stratified_classification_split, detach_tree
from .utils import rand, randint
from .scm import WeightedLayeredScalarSCM
from .observation import ScalarObservationHead
from .priors import sample_dirichlet, sample_connection_probs, sample_layer_op_probs
from .importance import mutual_information_importance, marginal_importance, loco_importance, permutation_importance


class SCMTask(GenerateTask):
    """
    Mixed tabular SCM with one-dimensional continuous latent nodes.
    Underlying SCM: every node is continuous and scalar.
    Observed feature: continuous scalar, prototype category, or binned category.
    Target: direct scalar readout from the final target node.
    """

    use_inference_mode = False

    CONTINUOUS = 0
    CATEGORICAL = 1

    def __init__(
            self,
            num_classes=None, 
            n_min=400, 
            n_max=512, 
            d_min=8, 
            d_max=16, 
            test_frac=0.15, 
            p_missing=0.05, 
            device=None, 
            dag_seed=None, 
            aleatoric_seed=None, 
            x_seed=None,
            num_roots=4, 
            num_layers=3, 
            final_width=1,
            connection_probs=((0.20, 0.50), (0.40, 0.80)), 
            source_prior_probs=(0.45, 0.20, 0.15, 0.05),
            arity_probs=(2.5, 4.5, 3.0), 
            unary_op_probs=(0.5, 1.5, 2.0, 2.0, 1.5, 1.0, 1.5, 0.75), 
            binary_op_probs=(2.5, 2.0, 3.5, 2.0, 1.5), 
            ternary_op_probs=(2.0, 3.0, 2.0, 3.0, 1.5), 
            scale_min=0.25, 
            scale_max=4.0,
            observation_type_probs=(6.0, 2.0, 2.0), 
            categorical_cardinalities=(2, 3, 4, 5, 6), 
            categorical_cardinality_probs=(0.40, 0.30, 0.18, 0.08, 0.04),
            min_samples_per_category=8, 
            min_component_weight=0.05, 
            observation_noise_scale=0.03,
            generate_importance=True,
            importance_method="eigen_90",
            importance_methods=None,
    ):

        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.num_classes = None if num_classes is None else int(num_classes)
        if self.num_classes is not None and self.num_classes < 2:
            raise ValueError("num_classes must be None or at least 2.")

        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.d_min = int(d_min)
        self.d_max = int(d_max)
        self.test_frac = float(test_frac)
        self.p_missing = float(p_missing)

        self.g_dag, self.dag_seed = make_gen(self.device, dag_seed)
        self.g_aleatoric, self.aleatoric_seed = make_gen(self.device, aleatoric_seed)
        self.g_x, self.x_seed = make_gen(self.device, x_seed)

        self.n = int(randint(self.n_min, self.n_max + 1, (), self.g_dag, self.device).item())

        self.num_roots = int(num_roots)
        self.num_layers = int(num_layers)
        self.final_width = int(final_width)

        self.connection_probs = sample_connection_probs(connection_probs, generator=self.g_dag, device=self.device, expected_len=self.num_layers - 1)
        self.source_prior_probs = source_prior_probs

        self.arity_probs = sample_layer_op_probs(arity_probs, self.g_dag, self.device, 3, self.num_layers - 1)
        self.unary_op_probs = sample_layer_op_probs(unary_op_probs, self.g_dag, self.device, 8, self.num_layers - 1)
        self.binary_op_probs = sample_layer_op_probs(binary_op_probs, self.g_dag, self.device, 5, self.num_layers - 1)
        self.ternary_op_probs = sample_layer_op_probs(ternary_op_probs, self.g_dag, self.device, 5, self.num_layers - 1)

        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

        self.observation_type_probs = sample_dirichlet(observation_type_probs, generator=self.g_dag, device=self.device, expected_len=3)

        self.categorical_cardinalities = categorical_cardinalities
        self.categorical_cardinality_probs = categorical_cardinality_probs
        self.min_samples_per_category = min_samples_per_category
        self.min_component_weight = min_component_weight
        self.observation_noise_scale = observation_noise_scale

        self.generate_importance = bool(generate_importance)
        self.importance_method = str(importance_method)
        valid_methods = ("gradient", "eigen_top1", "eigen_90", "mi", "marginal", "loco", "permutation")
        if self.importance_method not in valid_methods:
            raise ValueError(f"Unknown importance_method: {self.importance_method}")

        if importance_methods is None:
            self.importance_methods = None
        else:
            if isinstance(importance_methods, str):
                raise TypeError("importance_methods must be a list or tuple of method names.")
            self.importance_methods = tuple(dict.fromkeys(importance_methods))
            unknown = set(self.importance_methods) - set(valid_methods)
            if unknown:
                raise ValueError(f"Unknown importance_methods: {sorted(unknown)}")

        
        self.importance_eps = 1e-3

        self.observation_kwargs = dict(
            observation_type_probs=self.observation_type_probs,
            categorical_cardinalities=self.categorical_cardinalities,
            categorical_cardinality_probs=self.categorical_cardinality_probs,
            min_samples_per_category=self.min_samples_per_category,
            min_component_weight=self.min_component_weight,
            observation_noise_scale=self.observation_noise_scale,
        )

        super().__init__()

    @staticmethod
    def _flatten(all_latents):
        values = []
        index = []

        for layer_idx, layer in enumerate(all_latents):
            for node_idx, value in enumerate(layer):
                values.append(value)
                index.append((layer_idx, node_idx))
        return values, index


    def _observe_features(self, flat_latents, feature_ids):
        n = flat_latents[0].shape[0]
        d = len(feature_ids)

        X = torch.empty(n, d, device=self.device, dtype=torch.float32)
        feature_type = torch.empty(d, device=self.device, dtype=torch.long)
        cardinality = torch.zeros(d, device=self.device, dtype=torch.long)
        type_ids = torch.empty(d, device=self.device, dtype=torch.long)
        quality = torch.zeros(d, device=self.device, dtype=torch.float32)
        retention = torch.ones(d, device=self.device, dtype=torch.float32)

        categorical_features_ok = True

        type_names = []
        prototypes = []
        thresholds = []
        heads = []

        for column, node_id in enumerate(feature_ids):
            head = ScalarObservationHead(generator=self.g_dag, device=self.device, **self.observation_kwargs)
            observed = head.observe(flat_latents[node_id], self.g_aleatoric)

            if observed.is_categorical:
                counts = torch.bincount(observed.values.long(), minlength=observed.cardinality)

                if bool((counts == 0).any()):
                    categorical_features_ok = False
                elif counts.min().float() / counts.max().float() < 0.05:
                    categorical_features_ok = False

            X[:, column] = observed.values.float()
            feature_type[column] = self.CATEGORICAL if observed.is_categorical else self.CONTINUOUS
            cardinality[column] = observed.cardinality
            type_ids[column] = observed.observation_type_id
            quality[column] = observed.quality_score
            retention[column] = observed.retention

            type_names.append(observed.observation_type_name)
            prototypes.append(observed.prototypes)
            thresholds.append(observed.thresholds)
            heads.append(head)

        return (X, feature_type, cardinality, type_ids, type_names, quality, retention, 
        prototypes, thresholds, heads, categorical_features_ok)

    @staticmethod
    def _importance_schedule(primary_method, importance_methods):
        methods = list(dict.fromkeys(importance_methods))
        methods = [m for m in methods if m != primary_method]
        methods.append(primary_method)

        graph_methods = {"gradient", "eigen_top1", "eigen_90"}
        remaining = sum(m in graph_methods for m in methods)

        schedule = []
        for method in methods:
            retain_graph = False
            if method in graph_methods:
                remaining -= 1
                retain_graph = remaining > 0
            schedule.append((method, retain_graph))

        return schedule

    def _generate(self):
        with torch.enable_grad():
            self.scm = WeightedLayeredScalarSCM(
                g_dag=self.g_dag, 
                g_x=self.g_x, 
                num_roots=self.num_roots, 
                num_layers=self.num_layers, 
                hidden_width_min=self.d_min, 
                hidden_width_max=self.d_max,
                final_width=self.final_width, 
                connection_probs=self.connection_probs,
                source_prior_probs=self.source_prior_probs, 
                arity_probs=self.arity_probs, 
                unary_op_probs=self.unary_op_probs,
                binary_op_probs=self.binary_op_probs, 
                ternary_op_probs=self.ternary_op_probs,
                scale_min=self.scale_min, 
                scale_max=self.scale_max, 
                device=self.device,
            )

            all_latents = self.scm.forward(self.n)
            flat_latents, flat_index = self._flatten(all_latents)

            feature_layer = len(self.scm.widths) - 2
            feature_ids = [
                global_id
                for global_id, (layer_idx, _) in enumerate(flat_index)
                if layer_idx == feature_layer
            ]
            self.d = len(feature_ids)

            selected_node_indices = [flat_index[global_id] for global_id in feature_ids]

            eigenvalues = None
            feature_importance = None

        (X_clean, feature_type, cardinality, type_ids, type_names, quality, 
        feature_retention, prototypes, thresholds, heads, categorical_features_ok) = self._observe_features(flat_latents, feature_ids)

        target_global_id = sum(self.scm.widths[:-1])
        feature_ids_tensor = torch.tensor(feature_ids, device=self.device, dtype=torch.long)
        feature_participation = (self.scm.connections[-1].adj[:, 0] != 0).long()
        assert feature_participation.shape == (self.d,)

        X_observed = X_clean.clone()
        missing_mask = rand(*X_observed.shape, generator=self.g_x, device=self.device) < self.p_missing
        X_observed[missing_mask] = torch.nan

        target_head = ScalarObservationHead(generator=self.g_dag, device=self.device, **self.observation_kwargs)

        target_latent = flat_latents[target_global_id]
        selected_latent_X = torch.cat([flat_latents[node_id] for node_id in feature_ids], dim=1)

        if self.num_classes is None:
            target_observed = target_head._continuous(target_latent.float(), self.g_aleatoric)
            y = target_observed.values
            self.n_classes = None
            target_ok = True

        else:
            # target_observed = target_head._target_discretization_baseline(target_latent, self.num_classes)
            target_observed = target_head._target_discretization(
                target_latent,
                X_clean,
                feature_type,
                #feature_importance,
                k=self.num_classes,
                generator=self.g_dag
            )
            if target_observed is None:
                target_ok = False
                y = torch.zeros(self.n, device=self.device, dtype=torch.long)
            else:
                y = target_observed.values.long()
                counts = torch.bincount(y, minlength=self.num_classes)
                target_ok = not bool((counts == 0).any()) and bool(counts.min().float() / counts.max().float() >= 0.05)

            self.n_classes = self.num_classes


        if self.num_classes is not None:
            train_idx, test_idx = stratified_classification_split(y=y.long(), test_frac=self.test_frac, generator=self.g_x, device=self.device)

        else:
            n_test = min(max(1, round(self.n * self.test_frac)), self.n - 2)
            order = torch.randperm(self.n, generator=self.g_x, device=self.device)
            train_idx = order[:-n_test]
            test_idx = order[-n_test:]

        pre_importance_valid = categorical_features_ok and target_ok
        multi = self.importance_methods is not None
        feature_importances = {} if multi else None
        importance_results_ok = {} if multi else None
        importance_errors = {} if multi else None

        if not self.generate_importance:
            importance_ok = True
        elif not pre_importance_valid:
            importance_ok = False

        else:
            if multi:
                schedule = self._importance_schedule(self.importance_method, self.importance_methods)
            else:
                schedule = [(self.importance_method, False)]

            for method, retain_graph in schedule:
                method_eigenvalues = None
                try:
                    if method == "gradient":
                        with torch.enable_grad():
                            importance = self.scm.compute_node_influence(all_latents=all_latents, node_indices=selected_node_indices, target_node_idx=0, retain_graph=retain_graph)
                    elif method == "eigen_top1":
                        with torch.enable_grad():
                            importance, method_eigenvalues, _, _ = self.scm.compute_eigen_importance(all_latents=all_latents, node_indices=selected_node_indices, target_node_idx=0, top_k=1, retain_graph=retain_graph)
                    elif method == "eigen_90":
                        with torch.enable_grad():
                            importance, method_eigenvalues, _, _ = self.scm.compute_eigen_importance(all_latents=all_latents, node_indices=selected_node_indices, target_node_idx=0, energy_threshold=0.9, retain_graph=retain_graph,)
                    else:
                        X_train_imp = X_observed[train_idx]
                        X_test_imp = X_observed[test_idx]
                        y_train_imp = y[train_idx]
                        y_test_imp = y[test_idx]

                        if method == "mi":
                            importance = mutual_information_importance(X_train_imp, y_train_imp, feature_type, self.num_classes, seed=self.x_seed)
                        elif method == "marginal":
                            importance = marginal_importance(
                                X_train_imp, y_train_imp,
                                X_test_imp, y_test_imp,
                                feature_type, self.num_classes
                            )
                        elif method == "loco":
                            importance = loco_importance(
                                X_train_imp, y_train_imp,
                                X_test_imp, y_test_imp,
                                feature_type, self.num_classes
                            )
                        elif method == "permutation":
                            importance = permutation_importance(
                                X_train_imp, y_train_imp,
                                X_test_imp, y_test_imp,
                                feature_type, self.num_classes,
                                seed=self.x_seed
                            )

                        importance = torch.tensor(importance, device=self.device, dtype=torch.float32)

                    if method in ("gradient", "eigen_top1", "eigen_90"):
                        importance = importance * feature_retention

                    importance = torch.nan_to_num(importance, nan=0.0, posinf=0.0, neginf=0.0)
                    method_ok = bool(importance.max() >= self.importance_eps and importance.sum() > 1e-12)
                    importance = importance / importance.sum().clamp_min(1e-12)

                except Exception as exc:
                    if not multi or method == self.importance_method:
                        raise

                    feature_importances[method] = None
                    importance_results_ok[method] = False
                    importance_errors[method] = f"{type(exc).__name__}: {exc}"
                    continue

                if multi:
                    feature_importances[method] = importance
                    importance_results_ok[method] = method_ok

                if method == self.importance_method:
                    feature_importance = importance
                    importance_ok = method_ok
                    eigenvalues = method_eigenvalues

        is_valid = categorical_features_ok and target_ok


        info = {
            "sampled_connection_probs": torch.tensor(self.connection_probs, device=self.device, dtype=torch.float32),
            "sampled_arity_probs": self.arity_probs,
            "sampled_unary_op_probs": self.unary_op_probs,
            "sampled_binary_op_probs": self.binary_op_probs,
            "sampled_ternary_op_probs": self.ternary_op_probs,
            "sampled_observation_type_probs": torch.tensor(self.observation_type_probs, device=self.device, dtype=torch.float32),

            "feature_type": feature_type,
            "cardinality": cardinality,
            "feature_observation_type_ids": type_ids,
            "feature_observation_type_names": type_names,
            "feature_observation_quality": quality,
            "feature_retention": feature_retention,
            "feature_prototypes": prototypes,
            "feature_thresholds": thresholds,
            "feature_ids": feature_ids_tensor,
            "feature_participation": feature_participation,

            "target_id": torch.tensor(target_global_id, device=self.device, dtype=torch.long),
            "feature_importance": feature_importance,
            "importance_method": self.importance_method if self.generate_importance else None,
            "importance_eigenvalues": eigenvalues,

            "is_valid": is_valid,
            "categorical_features_ok": categorical_features_ok,
            "target_ok": target_ok,
            "importance_ok": importance_ok,

            "layer_widths": torch.tensor(self.scm.widths, device=self.device, dtype=torch.long),
            "connection_probs": torch.tensor(self.scm.connection_probs, device=self.device, dtype=torch.float32),
            "adjacency_matrices": [connection.adj for connection in self.scm.connections],

            "missing_mask_train": missing_mask[train_idx],
            "missing_mask_test": missing_mask[test_idx],

            "selected_latent_X_train": selected_latent_X[train_idx],
            "selected_latent_X_test": selected_latent_X[test_idx],

            "target_latent_train": target_latent[train_idx, 0],
            "target_latent_test": target_latent[test_idx, 0],

        }

        if multi:
            info["feature_importances"] = feature_importances
            info["importance_results_ok"] = importance_results_ok
            info["importance_errors"] = importance_errors

        self.feature_type = feature_type
        self.cardinality = cardinality
        self.feature_observation_heads = heads
        self.target_observation_head = target_head
        self.n_features = self.d

        result = X_observed[train_idx], y[train_idx], X_observed[test_idx], y[test_idx], info
        return detach_tree(result)

    def visualize(self):
        return None

    def forward(self, X):
        del X
        return None