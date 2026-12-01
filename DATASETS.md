# Public dataset ingestion policy

V71 uses streaming-first ingestion so large public corpora need not be downloaded in full before inspection. The loader in `v71.data.huggingface` reads dataset-card metadata and requires an approved license before returning a stream.

## Important distinction

Publicly discoverable, publicly downloadable, and legally reusable for model training are different things. Dataset cards, upstream source media, privacy terms, attribution, non-commercial restrictions and jurisdiction-specific rules must be reviewed. A dataset index containing URLs does not itself grant rights to the linked media.

## Initial candidate sources

These are discovery candidates, not blanket approval to train every record:

| Dataset/source | Modality | Notes |
|---|---|---|
| Mozilla Common Voice | Audio + text | Mozilla states its language datasets are CC0; current downloads are managed through Mozilla Data Collective. See [dataset docs](https://common-voice.github.io/common-voice-docs/en/datasets/). |
| COCO | Image + text | Check current release terms and underlying image attribution before use. |
| Open Images | Image | Review official terms, annotations and image-level rights. |
| WavCaps | Audio + text | Source collections have differing terms; verify each subset and intended use. |
| AudioSet | Audio | Access and underlying media terms require review; labels do not grant rights to all source media. |
| Ego4D / FineVideo | Video | Access agreements, participant privacy and dataset-specific licenses must be checked before training. |
| LAION indexes | Image + text metadata | An index of URLs is not a redistribution license for linked images; fetch only individually reviewed material. |

## Ingestion stages

1. Discover the dataset and pin an immutable revision/version.
2. Read its official dataset card and upstream license/terms.
3. Record license identifier, source URL, access date, attribution and restrictions.
4. Approve only compatible terms; non-commercial/research-only licenses are opt-in, not in the default allowlist.
5. Stream a sample, inspect schema, duplicates, language balance, safety and personal data.
6. Build train/validation/test splits with leakage checks and stable sample IDs.
7. Train in resumable shards and record dataset revision, sample counts, filtering decisions and checkpoint hashes.

The allowlist is a conservative first filter, not legal advice or proof that every underlying item is cleared.
