# PB-BO BERT assets

`adapter/` contains the trained `hw_mlm_adapter`, a 128-dimensional bottleneck adapter for `bert-base-uncased`. `prompt/param_value_description.txt` contains the parameter-value descriptions used by the feature builder.

The text features are the CLS-token activations from the final BERT layer's adapter down projection and activation. The adapter was trained with masked language modeling on hardware text and a parameter-description contrastive loss.

The offline search demo uses the bundled [offline feature pack](../offline_bo/) with the [pretrained checkpoint](../checkpoints/pretrained/model.pt). When rebuilding or subsetting that pack, pass `--reuse-bert data/offline_bo/embedding/bert_embeddings.pt` to keep the checkpoint's text feature basis. Cache reuse requires the adjacent `config_id_map.json`, `value_data.pt`, and `value_vocab.json`.

Fresh BERT encoding or adapter training creates a new text feature basis. Use that basis for both training and evaluation packs and train a paired PPA checkpoint. To encode features locally, run the builder from the repository root with the public BERT base model or a local model directory.

```bash
python -m scripts.build_offline_bo --base-model bert-base-uncased \
  --output-dir runs/offline_features
```

To train an adapter, supply your own hardware corpus. Omit `--init-adapter` to train a fresh adapter from `bert-base-uncased`. Pass `--init-adapter` to continue training an existing adapter, as in this example.

```bash
python -m scripts.train_text_adapter --base-model bert-base-uncased \
  --corpus /path/to/hardware-corpus.txt \
  --descriptions data/bert/prompt/param_value_description.txt \
  --init-adapter data/bert/adapter --output-dir runs/text-adapter
```
