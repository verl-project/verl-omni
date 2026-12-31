Utilities
============

Last updated: |today| (API docstrings are auto-generated).

This section documents the small set of cross-cutting utilities provided by
VeRL-Omni. Most other utilities (e.g. tracking, dataset collation) are
inherited from upstream
`verl <https://verl.readthedocs.io/en/latest/api/utils.html>`_ and are
documented there.

File System Utilities
------------------------

.. automodule:: verl_omni.utils.misc.fs
   :members: resolve_model_local_dir

FSDP Utilities
----------------

VeRL-Omni's :mod:`verl_omni.workers.engine.fsdp.utils.fsdp_utils` builds on
:mod:`verl.workers.engine.fsdp.utils.fsdp_utils` rather than reusing it verbatim.
``apply_fsdp2`` is adapted from upstream (the deltas are DIFF-marked: trainable
ignored parameters fail fast, and wrap targets nested in ignored subtrees are
skipped) so adapter-declared frozen subtrees stay unsharded.
``collect_lora_params`` wraps the upstream collector with an explicit
``adapter_name`` (named policy adapters), the diffusers layered walker with
``layer_prefixes``, and FSDP wrapper-token name cleaning.
``export_fsdp_lora_adapter`` and ``fsdp_summon_full_params`` are local
helpers: the first exports a PEFT adapter from a sharded FSDP checkpoint
without instantiating the model, the second wraps the parameters of an FSDP
module in the ``summon_full_params`` context. On an FSDP2 model it applies
that FSDP1 context to each nested ``fully_shard`` submodule and skips the
root; the FSDP1 context does not unshard FSDP2 parameters, so the helper
never unshards an FSDP2 model.

.. autofunction:: verl_omni.workers.engine.fsdp.utils.fsdp_utils.apply_fsdp2
.. autofunction:: verl_omni.workers.engine.fsdp.utils.fsdp_utils.collect_lora_params
.. autofunction:: verl_omni.workers.engine.fsdp.utils.fsdp_utils.export_fsdp_lora_adapter
.. autofunction:: verl_omni.workers.engine.fsdp.utils.fsdp_utils.fsdp_summon_full_params

Dataset Utilities
------------------

VeRL-Omni's RLHF dataset class is a thin subclass of
:class:`verl.utils.dataset.rl_dataset.RLHFDataset` that adds an optional
``negative_prompt`` channel for classifier-free guidance. The ``get_collate_fn``, 
``get_dataset_class``, ``create_rl_dataset`` and ``create_rl_sampler`` helpers
keep callers importing dataset utilities from a single module.

.. autoclass:: verl_omni.utils.dataset.rl_dataset.RLHFDataset
   :members: __init__, __getitem__

.. autofunction:: verl_omni.utils.dataset.rl_dataset.get_collate_fn

.. autofunction:: verl_omni.utils.dataset.rl_dataset.get_dataset_class

.. autofunction:: verl_omni.utils.dataset.rl_dataset.create_rl_dataset

Diffusion Padding Utilities
----------------------------

See :func:`verl_omni.workers.utils.padding.embeds_padding_2_no_padding` in
the :doc:`workers` section.

vLLM-Omni LoRA Hooks
----------------------

See :class:`verl_omni.workers.rollout.vllm.utils.omni.OmniTensorLoRARequest` and
:class:`verl_omni.workers.rollout.vllm.utils.omni.VLLMOmniHijack` in the
:doc:`rollout` section.

Tracking Utilities
------------------

VeRL-Omni reuses :mod:`verl.utils.logger.tracking` and adds a helper to wrap validation
samples (images and videos) as ``wandb`` media before logging.

.. autofunction:: verl_omni.utils.logger.tracking.wrap_val_samples_for_wandb
