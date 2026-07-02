# GR00T N1.7 option map

This audit pins the LeRobot integration to `nvidia/GR00T-N1.7-3B` revision `2fc962b973bccdd5d8ce4f67cc63b264d6886495` and cross-checks the implementation against NVIDIA Isaac-GR00T source revision `ab88b50`.

Canonical sources: [base model](https://huggingface.co/nvidia/GR00T-N1.7-3B), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T).

## Pruning rule

The serialized base `config.json` and `processor_config.json` define the checkpoint option surface. An absent key is not exposed as a LeRobot GR00T option unless LeRobot needs it for its policy interface, checkpoint selection, dataset adaptation, optimizer preset, or Hub integration. Architecture values omitted by the checkpoint but required by its tensor shapes are constants, not user options.

`clip_outliers` is the important edge case: it is absent from the base processor JSON, but NVIDIA backfills it to `true` in `Gr00tN1d7Processor.from_pretrained`. LeRobot therefore always clips normalized state/action values and no longer serializes a `clip_outliers` toggle.

## Base model `config.json`

| Option                        | Serialized value                                                                                                                                                                                               |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `action_horizon`              | `40`                                                                                                                                                                                                           |
| `add_pos_embed`               | `true`                                                                                                                                                                                                         |
| `apply_sincos_state_encoding` | `false`                                                                                                                                                                                                        |
| `architectures`               | `["Gr00tN1d7"]`                                                                                                                                                                                                |
| `attn_dropout`                | `0.2`                                                                                                                                                                                                          |
| `backbone_embedding_dim`      | `2048`                                                                                                                                                                                                         |
| `color_jitter_params`         | `{"brightness":0.3,"contrast":0.4,"hue":0.08,"saturation":0.5}`                                                                                                                                                |
| `crop_fraction`               | `0.95`                                                                                                                                                                                                         |
| `diffusion_model_cfg`         | `{"attention_head_dim":48,"dropout":0.2,"final_dropout":true,"interleave_self_attention":true,"norm_type":"ada_norm","num_attention_heads":32,"num_layers":32,"output_dim":1024,"positional_embeddings":null}` |
| `dtype`                       | `"bfloat16"`                                                                                                                                                                                                   |
| `exclude_state`               | `false`                                                                                                                                                                                                        |
| `formalize_language`          | `true`                                                                                                                                                                                                         |
| `hidden_size`                 | `1024`                                                                                                                                                                                                         |
| `image_crop_size`             | `[230,230]`                                                                                                                                                                                                    |
| `image_target_size`           | `[256,256]`                                                                                                                                                                                                    |
| `letter_box_transform`        | `false`                                                                                                                                                                                                        |
| `load_bf16`                   | `true`                                                                                                                                                                                                         |
| `max_action_dim`              | `132`                                                                                                                                                                                                          |
| `max_num_embodiments`         | `32`                                                                                                                                                                                                           |
| `max_seq_len`                 | `1024`                                                                                                                                                                                                         |
| `max_state_dim`               | `132`                                                                                                                                                                                                          |
| `model_dtype`                 | `"bfloat16"`                                                                                                                                                                                                   |
| `model_name`                  | `"nvidia/Cosmos-Reason2-2B"`                                                                                                                                                                                   |
| `model_type`                  | `"Gr00tN1d7"`                                                                                                                                                                                                  |
| `noise_beta_alpha`            | `1.5`                                                                                                                                                                                                          |
| `noise_beta_beta`             | `1.0`                                                                                                                                                                                                          |
| `noise_s`                     | `0.999`                                                                                                                                                                                                        |
| `num_inference_timesteps`     | `4`                                                                                                                                                                                                            |
| `num_timestep_buckets`        | `1000`                                                                                                                                                                                                         |
| `random_history_crop`         | `true`                                                                                                                                                                                                         |
| `random_rotation_angle`       | `0`                                                                                                                                                                                                            |
| `reproject_vision`            | `false`                                                                                                                                                                                                        |
| `rtc_ramp_rate`               | `6.0`                                                                                                                                                                                                          |
| `select_layer`                | `16`                                                                                                                                                                                                           |
| `shortest_image_edge`         | `256`                                                                                                                                                                                                          |
| `state_dropout_prob`          | `0.2`                                                                                                                                                                                                          |
| `state_gaussian_noise_std`    | `0.0`                                                                                                                                                                                                          |
| `transformers_version`        | `"4.57.1"`                                                                                                                                                                                                     |
| `tune_diffusion_model`        | `true`                                                                                                                                                                                                         |
| `tune_linear`                 | `true`                                                                                                                                                                                                         |
| `tune_llm`                    | `true`                                                                                                                                                                                                         |
| `tune_projector`              | `true`                                                                                                                                                                                                         |
| `tune_top_llm_layers`         | `0`                                                                                                                                                                                                            |
| `tune_visual`                 | `true`                                                                                                                                                                                                         |
| `tune_vlln`                   | `true`                                                                                                                                                                                                         |
| `use_albumentations`          | `true`                                                                                                                                                                                                         |
| `use_alternate_vl_dit`        | `true`                                                                                                                                                                                                         |
| `use_flash_attention`         | `true`                                                                                                                                                                                                         |
| `use_future_tokens`           | `false`                                                                                                                                                                                                        |
| `use_mean_std`                | `false`                                                                                                                                                                                                        |
| `use_percentiles`             | `true`                                                                                                                                                                                                         |
| `use_vl_self_attention`       | `true`                                                                                                                                                                                                         |
| `use_vlln`                    | `true`                                                                                                                                                                                                         |
| `vl_self_attention_cfg`       | `{"attention_head_dim":64,"dropout":0.2,"final_dropout":true,"num_attention_heads":32,"num_layers":4,"positional_embeddings":null}`                                                                            |

## Base processor `processor_config.json`

| Option                        | Serialized value                                                | LeRobot handling                                                 |
| ----------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------- |
| `apply_sincos_state_encoding` | `false`                                                         | Base disables it; no alternate LeRobot path.                     |
| `color_jitter_params`         | `{"brightness":0.3,"contrast":0.4,"hue":0.08,"saturation":0.5}` | Training metadata; the inference processor does not expose it.   |
| `crop_fraction`               | `0.95`                                                          | Loaded into `GrootN17VLMEncodeStep`.                             |
| `exclude_state`               | `false`                                                         | Base disables it; no alternate LeRobot path.                     |
| `formalize_language`          | `true`                                                          | Loaded into `GrootN17PackInputsStep`.                            |
| `image_crop_size`             | `[230,230]`                                                     | Loaded into `GrootN17VLMEncodeStep`.                             |
| `image_target_size`           | `[256,256]`                                                     | Loaded into `GrootN17VLMEncodeStep`.                             |
| `letter_box_transform`        | `false`                                                         | Loaded; base value is `false`.                                   |
| `max_action_dim`              | `132`                                                           | Mirrored by `GrootConfig.max_action_dim`.                        |
| `max_action_horizon`          | `40`                                                            | Controls native padding/masks.                                   |
| `max_state_dim`               | `132`                                                           | Mirrored by `GrootConfig.max_state_dim`.                         |
| `random_rotation_angle`       | `0`                                                             | Training metadata; base value disables rotation.                 |
| `shortest_image_edge`         | `256`                                                           | Loaded into `GrootN17VLMEncodeStep`.                             |
| `state_dropout_prob`          | `0.2`                                                           | Loaded and active only during training.                          |
| `use_albumentations`          | `true`                                                          | Selects the checkpoint-compatible cv2/Albumentations image path. |
| `use_mean_std`                | `false`                                                         | Base disables it; LeRobot uses min/max normalization.            |
| `use_percentiles`             | `true`                                                          | Selects q01/q99 for absolute groups.                             |
| `use_relative_action`         | `true`                                                          | Controls grouped relative normalization/decoding.                |
| `modality_configs`            | `8 embodiments`                                                 | Selects video/state/action/language layouts by `embodiment_tag`. |

Each modality entry uses `delta_indices` and `modality_keys`; action entries additionally use `action_configs` with `rep`, `type`, `format`, and `state_key`.

## LeRobot `GrootConfig`

| Option                    | LeRobot default        | Upstream mapping / reason retained                                                   |
| ------------------------- | ---------------------- | ------------------------------------------------------------------------------------ |
| `n_obs_steps`             | `1`                    | Required LeRobot policy interface.                                                   |
| `chunk_size`              | `40`                   | LeRobot action sampling; matches base `action_horizon=40`.                           |
| `n_action_steps`          | `40`                   | LeRobot execution queue; capped by checkpoint cadence.                               |
| `max_state_dim`           | `132`                  | Base model and processor.                                                            |
| `max_action_dim`          | `132`                  | Base model and processor.                                                            |
| `normalization_mapping`   | `IDENTITY`             | Required LeRobot interface; GR00T processors normalize internally.                   |
| `base_model_path`         | `nvidia/GR00T-N1.7-3B` | Selects model weights and sidecars.                                                  |
| `action_decode_transform` | `auto`                 | LeRobot environment adapter; resolves LIBERO convention.                             |
| `embodiment_tag`          | `new_embodiment`       | Selects processor modalities/statistics; also in NVIDIA fine-tune config.            |
| `tune_llm`                | `false`                | Base model key; LeRobot fine-tune override.                                          |
| `tune_visual`             | `false`                | Base model key; LeRobot fine-tune override.                                          |
| `tune_projector`          | `true`                 | Base model key.                                                                      |
| `tune_diffusion_model`    | `true`                 | Base model key.                                                                      |
| `tune_vlln`               | `true`                 | Base model key.                                                                      |
| `tune_top_llm_layers`     | `0`                    | Base model key.                                                                      |
| `num_inference_timesteps` | `checkpoint (4)`       | Base model key; `None` preserves checkpoint value.                                   |
| `rtc_ramp_rate`           | `checkpoint (6.0)`     | Base model key; `None` preserves checkpoint value.                                   |
| `use_flash_attention`     | `true`                 | Base model key; falls back to SDPA if unavailable.                                   |
| `use_relative_actions`    | `true`                 | Maps to processor `use_relative_action`.                                             |
| `relative_exclude_joints` | `[gripper]`            | Synthesizes per-group `action_configs` for new LeRobot embodiments.                  |
| `optimizer_lr`            | `1e-4`                 | NVIDIA fine-tune/LeRobot optimizer preset.                                           |
| `optimizer_betas`         | `(0.9, 0.999)`         | NVIDIA AdamW training contract.                                                      |
| `optimizer_eps`           | `1e-8`                 | NVIDIA AdamW training contract.                                                      |
| `optimizer_weight_decay`  | `1e-5`                 | NVIDIA fine-tune/LeRobot optimizer preset.                                           |
| `warmup_ratio`            | `0.05`                 | NVIDIA fine-tune/LeRobot scheduler preset.                                           |
| `max_steps`               | `10000`                | Converts the preset warmup ratio to steps; actual run length is top-level `--steps`. |
| `use_bf16`                | `true`                 | LeRobot autocast control; checkpoint uses BF16.                                      |
| `model_params_fp32`       | `true`                 | LeRobot master-parameter precision matching NVIDIA training.                         |

Inherited LeRobot/Hub fields remain available: `input_features`, `output_features`, `device`, `use_amp`, `use_peft`, `push_to_hub`, `repo_id`, `private`, `tags`, `license`, `pretrained_path`, and `pretrained_revision`. They are framework fields, not GR00T model options.

## Pruned options

Removed from `GrootConfig` because they were legacy N1.5, external-runner, or never-wired fields:

`image_size`, `tokenizer_assets_repo`, `lora_rank`, `lora_alpha`, `lora_dropout`, `lora_full_model`, `video_backend`, `balance_dataset_weights`, `balance_trajectory_weights`, `dataset_paths`, `output_dir`, `save_steps`, `batch_size`, `dataloader_num_workers`, `report_to`, and `resume`.

Removed from the local model fallback config because the base checkpoint does not serialize them: `backbone_model_type`, `model_revision`, `backbone_trainable_params_fp32`, `use_albumentations_transforms`, `extra_augmentation_config`, `use_relative_action`, `input_embedding_dim`, `state_history_length`, and `attend_text_every_n_blocks`. The required architecture values are fixed constants (`1536`, `1`, and `2`) or fixed behavior.

Removed from serialized processor steps: `normalize_min_max`, `clip_outliers`, `clip_normalized_action`, `libero_gripper_action`, and `libero_gripper_binarize`. Normalization and clipping are fixed base behavior; LIBERO handling uses `action_decode_transform` only.

## Tree-shaking result

Command: `uvx vulture src/lerobot/policies/groot tests/policies/groot --min-confidence 80 --sort-by-size`.

The first run found three 100%-confidence unused constructor parameters: `attention_type` and two copies of `num_embeds_ada_norm` in `cross_attention_dit.py`. They were removed. The post-prune run reports no findings at 80% or higher.

At 60% Vulture reports dynamic framework hooks such as `config_class`, `select_action`, processor `get_config`/`state_dict`/`load_state_dict`/`transform_features`, and lazy registration. These are called through LeRobot, PyTorch, Transformers, or processor registries and are intentionally retained.
