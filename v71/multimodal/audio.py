"""Audio adapter placeholder; no audio encoder is shipped in this version."""
class AudioAdapter:
    modality = "audio"

    def normalize(self, payload, **metadata):
        raise NotImplementedError("Audio encoder integration is not implemented yet")
