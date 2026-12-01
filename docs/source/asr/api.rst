NeMo ASR API
============


Model Classes
-------------

.. autoclass:: nemo.collections.asr.models.EncDecCTCModel
    :show-inheritance:
    :members: transcribe, change_vocabulary, setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecCTCModelBPE
    :show-inheritance:
    :members: transcribe, change_vocabulary, setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecRNNTModel
    :show-inheritance:
    :members: transcribe, change_vocabulary, setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecRNNTBPEModel
    :show-inheritance:
    :members: transcribe, change_vocabulary, setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecRNNTBPEModelWithPrompt
    :show-inheritance:
    :members: transcribe, forward, resolve_prompt_language, set_inference_prompt, initialize_prompt_feature, change_vocabulary, setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecHybridRNNTCTCBPEModelWithPrompt
    :show-inheritance:
    :members: transcribe, set_inference_prompt, initialize_prompt_feature, change_vocabulary, setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecMultiTalkerRNNTBPEModel
    :show-inheritance:
    :members: transcribe, change_vocabulary, setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecClassificationModel
    :show-inheritance:
    :members: setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


.. autoclass:: nemo.collections.asr.models.EncDecSpeakerLabelModel
    :show-inheritance:
    :members: setup_training_data, setup_optimization, setup_validation_data, setup_test_data, register_artifact


Auxiliary CTC loss of EncDecMultiTaskModel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``model.aux_ctc`` adds a CTC head on the encoder output of ``EncDecMultiTaskModel`` and trains with
``(1 - ctc_loss_weight) * attention loss + ctc_loss_weight * CTC loss``, in the padded and in the sequence-packed training step.
The CTC targets are the transcript tokens without the prompt; the Canary prompt formats already leave the end-of-text token out of them.
The section has the schema and the defaults of the ``aux_ctc`` section of the hybrid RNNT-CTC models
(``EncDecHybridRNNTCTCModel``), so that a weight or a reduction means the same in both:

* ``decoder``: the config of the CTC head, e.g. a ``ConvASRDecoder``. ``feat_in: null`` takes the encoder output size and ``num_classes: -1`` the classes of the tokenizer (the blank is one more); both are written back to the config.
* ``ctc_loss_weight`` (default ``0.5``): a number between 0 and 1, both excluded; at 0 nothing would train the CTC head, at 1 the attention decoder would get no loss.
* ``ctc_reduction`` (default ``mean_batch``): a reduction of ``CTCLoss``. ``mean_volume`` divides the CTC loss by the number of target tokens (at least 1, so that a batch of empty transcripts stays finite), a per-token loss like the attention cross-entropy.
* ``zero_infinity`` (default ``true``, the fixed value of the hybrid models): a transcript with more tokens than its utterance has encoder frames gets a zero CTC loss and gradient, so that it trains on the attention loss alone; ``false`` makes the loss infinite instead.

``decoding`` and ``use_cer``, which configure the CTC decoding of the hybrid models' validation, raise ``ValueError``.

The CTC head serves only as this auxiliary training loss: validation and inference (``transcribe``) use the attention decoder alone,
so ``val_loss`` is the attention loss, comparable with the logged ``train_attn_loss`` rather than with the mixed ``train_loss``.


.. _asr-api-modules:

Modules
-------

.. autoclass:: nemo.collections.asr.modules.ConvASREncoder
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.modules.ConvASRDecoder
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.modules.ConvASRDecoderClassification
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.modules.SpeakerDecoder
    :show-inheritance:
    :members:

.. _conformer-encoder-api:

.. autoclass:: nemo.collections.asr.modules.ConformerEncoder
    :show-inheritance:
    :members:


.. _transformer-encoder-api:

.. autoclass:: nemo.collections.asr.modules.TransformerEncoder
    :show-inheritance:
    :members:


.. _streaming-transformer-encoder-api:

.. autoclass:: nemo.collections.asr.modules.StreamingTransformerEncoder
    :show-inheritance:
    :members:


.. _sequence-packed-teacher-forcing:

Sequence-packed teacher forcing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``TransformerDecoderNM.forward_packed`` (``nemo.collections.asr.modules.transformer.transformer``) runs the Transformer decoder in teacher forcing over token-flat inputs:
the target ids of all sequences in one row, the encoder states of all sequences in one row, and the sequence boundaries as explicit metadata instead of masks.
No padded position is computed, so a batch of mixed lengths costs its valid tokens only.
The result equals the rows of the padded ``forward`` at the valid positions, in batch order.

.. code-block:: python

    import torch

    from nemo.collections.asr.parts.packed_sequence import pack_encoder_output
    from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext

    # encoder_states: (B, T, D) with encoder_lengths: (B,), for example from ConformerEncoder.forward;
    # ConformerEncoder.forward_sequence_packed returns the PackedEncoderActivations directly
    packed_encoder = pack_encoder_output(encoder_states, encoder_lengths)
    encoder_context = PackedAttentionContext(packed_encoder)

    # input_ids: (B, U) with input_lengths: (B,); the valid ids of all sequences, in batch order
    valid = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :] < input_lengths[:, None]
    decoder_context = PackedAttentionContext.from_lengths(input_lengths)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = decoder.forward_packed(input_ids[valid], decoder_context, packed_encoder.data, encoder_context)
    # hidden: (sum(input_lengths), D); the log probabilities follow as in the padded path

The attention of the packed path runs variable-length FlashAttention, which sets the requirements on CUDA:

* float16 or bfloat16 inputs, in training through ``torch.autocast``;
* a head width (``hidden_size / num_attention_heads``) of at most 256 and divisible by 8;
* a GPU of compute capability 8.0 (Ampere) or newer.

Other CUDA inputs, float32 among them, raise ``NotImplementedError`` instead of falling back to a slower path.
On the CPU the sequences are attended one at a time with dense attention in any dtype, which is the reference of the unit tests.

The packed path covers the training forward and backward and leaves out what the padded ``forward`` does beyond that:

* no incremental decoding: ``return_mems`` raises, the decoder memories of the generators are not formed;
* no attention scores: the ``return_xatt_scores`` output of the cross-attention sublayers is empty, the fused kernels do not form the weights;
* no adapters: a decoder block with an enabled adapter raises;
* the causal mask is the standard one, a ``diagonal`` other than 0 raises;
* learned positional encodings bound the sequence length by ``max_sequence_length`` as in the padded path;
* a sequence without encoder states gets a zero cross-attention context, where the padded ``forward`` attends uniformly over its masked frames.

``EncDecMultiTaskModel`` trains on sequence-packed batches when ``model.train_ds.pack_sequences`` is true.
``PromptedAudioToTextLhotseDataset`` then collates a ``PackedPromptedAudioToTextMiniBatch`` (the samples of all utterances in one row, with their lengths and boundaries),
and ``training_step`` runs the preprocessor, ``ConformerEncoder.forward_sequence_packed``, ``TransformerDecoderNM.forward_packed`` and the losses on token-flat tensors.
Fill such batches to a budget of encoder frames with ``use_packed_sequence_sampling: true`` and ``batch_tokens`` (see the Lhotse dataloading documentation).
The model raises at setup for the settings the packed step does not support:

* ``pack_sequences`` in ``validation_ds`` or ``test_ds``: evaluation runs on padded batches;
* a Transformer encoder between encoder and decoder (``transf_encoder.num_layers`` above 0);
* ``loss.predict_last_k`` other than 0, which would keep the last tokens of the whole packed batch;
* an encoder without ``forward_sequence_packed`` (``ConformerEncoder`` has one);
* a CTC head (``model.aux_ctc.decoder``) without ``forward_packed`` (``ConvASRDecoder`` has one), or with adapters.

The packed step logs the losses, ``learning_rate``, ``batch_size``, ``num_frames`` and ``num_tokens``; its batches have no padding, so it does not log ``input_to_padding_ratio`` and ``output_to_padding_ratio``,
and it does not decode its batch, so it logs no ``training_batch`` metrics.

In multi-GPU training, ``encoder.sync_max_audio_length: false`` keeps the encoder from reading the longest length across ranks back to the host at every step.

When every utterance of a packed batch is single-source mono 16-bit PCM audio from a file or from memory (tarred datasets) without audio transforms, the data loader workers decode the waveforms as 16-bit integers and keep them as ``int16`` through collation, pinning and the copy to the GPU (half the bytes of ``float32``);
the preprocessor's ``forward_packed`` divides them by 32768 on the GPU, which gives the ``float32`` samples bit for bit.
A batch with any other utterance (another sample format, audio transforms such as resampling or speed perturbation, several channels, other sources) carries the ``float32`` samples that Lhotse reads, so the features and the training are the same either way.

``model.encoder.compile_packed_layers: true`` compiles the layers of the sequence-packed encoder forward with ``torch.compile``,
and ``model.transf_decoder.config_dict.compile_packed_layers: true`` the blocks of the packed decoder forward,
which speeds up the training step; evaluation and decoding run the padded forward, which is not compiled.
The first training steps take longer while the layers compile; batches of other sizes reuse the compiled layers.
The values differ from the uncompiled layers by floating-point rounding, and dropout draws other random masks.
The option cannot be combined with activation checkpointing of the encoder layers: the encoder raises an error.
It needs a PyTorch whose ``torch._dynamo.config`` has ``optimize_ddp`` (written for torch 2.12): with another, the encoder and the decoder raise an error when they are built.

``model.preprocessor.compile_packed: true`` compiles the feature computation of the sequence-packed training step (``train_ds.pack_sequences``) with ``torch.compile``,
which speeds up the preprocessor; the STFT itself is not compiled, and evaluation and decoding run the uncompiled padded frontend.
The first training steps take longer while it compiles, and the features equal those of the uncompiled frontend up to floating-point rounding.
It needs the same PyTorch as ``compile_packed_layers`` (one whose ``torch._dynamo.config`` has ``optimize_ddp``): with another, the preprocessor raises an error when it is built.

.. _rnn-encoder-api:

.. autoclass:: nemo.collections.asr.modules.RNNEncoder
    :show-inheritance:
    :members:

.. _rnnt-decoder-api:

.. autoclass:: nemo.collections.asr.modules.RNNTDecoder
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.modules.StatelessTransducerDecoder
    :show-inheritance:
    :members:

.. _rnnt-joint-api:

.. autoclass:: nemo.collections.asr.modules.RNNTJoint
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.modules.SampledRNNTJoint
    :show-inheritance:
    :members:


Mixins
------

.. autoclass:: nemo.collections.asr.parts.mixins.mixins.ASRBPEMixin
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.mixins.mixins.ASRModuleMixin
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.mixins.rnnt_restart_mixin.RNNTRestartMixin
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.mixins.transcription.TranscriptionMixin
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.mixins.transcription.TranscribeConfig
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.mixins.interctc_mixin.InterCTCMixin
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.mixins.multitalker_asr_mixins.SpeakerKernelMixin
    :show-inheritance:
    :members: 

.. _asr-api-datasets:

Datasets
--------

Character Encoding Datasets
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.data.audio_to_text.AudioToCharDataset
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.data.audio_to_text.TarredAudioToCharDataset
    :show-inheritance:
    :members:


Text-to-Text Datasets
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.data.text_to_text.TextToTextDataset
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.data.text_to_text.TextToTextIterableDataset
    :show-inheritance:
    :members:


Speaker-Tagged Datasets for Multitalker ASR models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.data.audio_to_text_lhotse_speaker.LhotseSpeechToTextSpkBpeDataset
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.data.audio_to_diar_label_lhotse.LhotseAudioToSpeechE2ESpkDiarDataset
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.data.data_simulation.MultiSpeakerSimulator
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.data.data_simulation.RIRMultiSpeakerSimulator
    :show-inheritance:
    :members:

Subword Encoding Datasets
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.data.audio_to_text.AudioToBPEDataset
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.data.audio_to_text.TarredAudioToBPEDataset
    :show-inheritance:
    :members:

.. _asr-audio-preprocessors:

Audio Preprocessors
-------------------

.. autoclass:: nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.modules.AudioToMFCCPreprocessor
    :show-inheritance:
    :members:

.. _asr-api-audio-augmentors:

Audio Augmentors
----------------

.. autoclass:: nemo.collections.asr.modules.SpectrogramAugmentation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.modules.CropOrPadSpectrogramAugmentation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.SpeedPerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.TimeStretchPerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.GainPerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.ImpulsePerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.ShiftPerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.NoisePerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.WhiteNoisePerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.RirAndNoisePerturbation
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.preprocessing.perturb.TranscodePerturbation
    :show-inheritance:
    :members:

Miscellaneous Classes
---------------------

CTC Decoding
~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.parts.submodules.ctc_decoding.CTCDecoding
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.ctc_decoding.CTCBPEDecoding
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.ctc_greedy_decoding.GreedyCTCInfer
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.ctc_beam_decoding.BeamCTCInfer
    :show-inheritance:
    :members:

RNNT Decoding
~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_decoding.RNNTDecoding
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_decoding.RNNTBPEDecoding
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_greedy_decoding.GreedyRNNTInfer
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_greedy_decoding.GreedyBatchedRNNTInfer
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_beam_decoding.BeamRNNTInfer
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_beam_decoding.BeamBatchedRNNTInfer
    :show-inheritance:
    :members:

TDT Decoding
~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_greedy_decoding.GreedyTDTInfer
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.rnnt_greedy_decoding.GreedyBatchedTDTInfer
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.tdt_beam_decoding.BeamTDTInfer
    :show-inheritance:
    :members:

.. autoclass:: nemo.collections.asr.parts.submodules.tdt_beam_decoding.BeamBatchedTDTInfer
    :show-inheritance:
    :members:

Hypotheses
~~~~~~~~~~

.. autoclass:: nemo.collections.asr.parts.utils.rnnt_utils.Hypothesis
    :show-inheritance:
    :no-members:

.. autoclass:: nemo.collections.asr.parts.utils.rnnt_utils.NBestHypotheses
    :show-inheritance:
    :no-members:

Adapter Networks
~~~~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.parts.submodules.adapters.multi_head_attention_adapter_module.MultiHeadAttentionAdapter
    :show-inheritance:
    :members:
    :member-order: bysource

.. autoclass:: nemo.collections.asr.parts.submodules.adapters.multi_head_attention_adapter_module.RelPositionMultiHeadAttentionAdapter
    :show-inheritance:
    :members:
    :member-order: bysource

.. autoclass:: nemo.collections.asr.parts.submodules.adapters.multi_head_attention_adapter_module.PositionalEncodingAdapter
    :show-inheritance:
    :members:
    :member-order: bysource

.. autoclass:: nemo.collections.asr.parts.submodules.adapters.multi_head_attention_adapter_module.RelPositionalEncodingAdapter
    :show-inheritance:
    :members:
    :member-order: bysource


Adapter Strategies
~~~~~~~~~~~~~~~~~~

.. autoclass:: nemo.collections.asr.parts.submodules.adapters.multi_head_attention_adapter_module.MHAResidualAddAdapterStrategy
    :show-inheritance:
    :members:
    :member-order: bysource
    :undoc-members: adapter_module_names

