r"""AFTools Checkpoint models for AF-Multimer."""
# Authors: Zilin Song.


import typing
import functools

import jax
import haiku as hk

from aftools import BaseModel
import aftools.utils as _u
import aftools.chkp  as _c


def _infer_for_checkpoint(features_pkl: _u.af.TAFFeatures, config: _u.af.TAFConfig):
  mod = _c.modules_multimer.InferForCheckpoint(config=config.model)
  results = mod(batch=features_pkl, is_training=False, return_representations=False, safe_key=None)
  return results


class InferForCheckpointModel(BaseModel):
  r"""AF-Multimer Checkpoint model that infers and tracks the checkpoints."""

  def __init__(self, config: _u.af.TAFConfig, params: _u.af.TAFParams, key: jax.random.KeyArray):
    r"""Create an AF-Multimer Checkpoint model that infers and tracks the checkpoints.

      Args:
        config (TAFConfig): The AF-Multimer configurations.
        params (TAFParams): The AF-Multimer parameters.
        key (jax.random.KeyArray): The JAX PRNG Key.
    """
    super().__init__(config=config, params=params, key=key, multimer_mode=True)

  def compile(self, layer_index: int) -> None:
    r"""Compile the model for inference.

      Args:
        layer_index (int): The Evoformer layer index in [0, 48] whose latent state is retrieved.
    """
    # config.
    self.config.update_from_flattened_dict({'model.global_config.aftools': dict(), })
    self.config.update_from_flattened_dict({
      'model.global_config.aftools.last_recycle': False,
      'model.global_config.aftools.chkp_layer_i': int(layer_index), })
    # params.
    prefix = _c.modules_multimer.MODULE_SCOPE['InferForCheckpoint']
    self.params = _u.af.prep_params(params=self.params, prefix=prefix, layer_index=0)
    # pred function.
    self.f_pred = hk.transform(f=functools.partial(_infer_for_checkpoint, config=self.config)).apply
    self.f_pred = jax.jit(self.f_pred)

  def predict(self, features_pkl: _u.af.TAFFeatures) -> _u.af.TAFResults:
    r"""Predict with the model.

      Args:
        features_pkl (TAFFeatures): From `np.load('features.pkl', allow_pickle=True)`.

      Returns:
        results (TAFResults): The AF-Multimer outputs.
    """
    results = self.f_pred(self.params, self.key, features_pkl)
    return results


def _infer_from_structmod(reprs: _u.af.TAFFeatures,
                          batch: _u.af.TAFFeatures,
                          config: _u.af.TAFConfig,
                          ) -> _u.af.TAFResults:
  mod            = _c.modules_multimer.InferFromStructmod(config=config)
  mod_confidence = _c.AFMultimerConfidenceModule(config=config)
  results            = mod(reprs=reprs, batch=batch, is_training=False)
  results_confidence = mod_confidence(results=results, batch=batch)
  results.update({'confidence': results_confidence})
  return results


def _infer_from_evoformer(reprs: _u.af.TAFFeatures,
                          batch: _u.af.TAFFeatures,
                          config: _u.af.TAFConfig,
                          ) -> _u.af.TAFResults:
  mod            = _c.modules_multimer.InferFromEvoformer(config=config)
  mod_confidence = _c.AFMultimerConfidenceModule(config=config)
  results            = mod(reprs=reprs, batch=batch, is_training=False)
  results_confidence = mod_confidence(results=results, batch=batch)
  results.update({'confidence': results_confidence})
  return results


def infer_func(layer_index: int) -> _c.models._TFunc:
  r"""Get the AF-Multimer checkpoint inference function.

    Args:
      layer_index (int): The Evoformer layer index in [0, 48] whose latent state is retrieved.

    Returns:
      f_infer (Callable):
        The AF-Multimer checkpoint inference function.
        Input:
          reprs  (TAFFeatures): The AF-Multimer checkpoint representations.
          batch  (TAFFeatures): The AF-Multimer batch features.
          config (TAFConfig):   The AF-Multimer configurations.
        Output:
          results (TAFResults): The AF-Multimer outputs.
  """
  if layer_index == 48:               return _infer_from_structmod
  if layer_index in tuple(range(48)): return _infer_from_evoformer
  raise ValueError(f"Illegal input: `layer_index={layer_index}`.")


def infer_scope(layer_index: int) -> str:
  r"""Get the AF-Multimer checkpoint inference function.

    Args:
      layer_index (int): The Evoformer layer index in [0, 48] whose latent state is retrieved.

    Returns:
      prefix (str): The prefix to the parameter scope.
  """
  module_scope_key = None
  if layer_index == 48:               module_scope_key = 'InferFromStructmod'
  if layer_index in tuple(range(48)): module_scope_key = 'InferFromEvoformer'
  if module_scope_key is not None: return _c.modules_multimer.MODULE_SCOPE[module_scope_key]
  raise ValueError(f"Illegal input: `layer_index={layer_index}`.")


class InferFromCheckpointModel(BaseModel):
  r"""The AF-Multimer Checkpoint model that infers from the checkpoints."""

  def __init__(self, config: _u.af.TAFConfig, params: _u.af.TAFParams, key: jax.random.KeyArray):
    r"""Create an AF-Multimer Checkpoint model that infers from the checkpoints.

      Args:
        config (TAFConfig): The AF-Multimer configurations.
        params (TAFParams): The AF-Multimer parameters.
        key (jax.random.KeyArray): The JAX PRNG key.
    """
    super().__init__(config=config, params=params, key=key, multimer_mode=True)

  def compile(self, batch: _u.af.TAFFeatures) -> None:
    r"""Compile the model for inference.

      Args:
        batch (TAFFeatures): The AF-Multimer batch features.
    """
    layer_index = batch['aftools_layer_index']
    # params.
    prefix = infer_scope(layer_index=layer_index)
    self.params = _u.af.prep_params(params=self.params, prefix=prefix, layer_index=layer_index)
    # pred function.
    f_pred = infer_func(layer_index=layer_index)
    self.f_pred = hk.transform(f=functools.partial(f_pred, batch=batch, config=self.config)).apply
    self.f_pred = jax.jit(self.f_pred)

  def predict(self, reprs: _u.af.TAFFeatures) -> _u.af.TAFResults:
    r"""Predict with the model.

      Args:
        reprs (TAFFeatures): The AF-Multimer checkpoint representations.

      Returns:
        results (TAFResults): The AF outputs.
    """
    results = self.f_pred(self.params, self.key, reprs)
    return results
