from ..config import DEFAULT_INVERSE_BACKEND, GenerationConfig
from ..generation.masking import ESMCMasker
from ..generation.service import EnzymeDesigner
from ..io.paths import DEFAULT_CHECKPOINT, PathLike
from ..structures import esm_if, protein_mpnn
from ..structures.folding import predict_structures
from .interfaces import WorkflowBackends

INVERSE_BACKENDS = {
    "proteinmpnn": protein_mpnn.inverse_fold_structures,
    "esmif": esm_if.inverse_fold_structures,
}


def default_backends(
    *, inverse_backend: str = DEFAULT_INVERSE_BACKEND, checkpoint: PathLike = DEFAULT_CHECKPOINT
) -> WorkflowBackends:
    """Build the workflow components without loading model weights."""
    try:
        inverse_fold = INVERSE_BACKENDS[inverse_backend]
    except KeyError:
        raise ValueError(f"Unknown inverse folding backend {inverse_backend!r}") from None

    def predict_kcat(samples, *, substrate):
        from ..scoring import kinetics

        return kinetics.predict_kcat(samples, substrate=substrate)

    def predict_km(samples, *, substrate):
        from ..scoring import kinetics

        return kinetics.predict_km(samples, substrate=substrate)

    def predict_pppl(samples, *, batch_size):
        from ..scoring import esmc_pseudo_perplexity

        return esmc_pseudo_perplexity.predict_pppl(samples, batch_size=batch_size)

    def predict_ppl(samples):
        from ..scoring import progen2_perplexity

        return progen2_perplexity.predict_ppl(samples)

    designer = EnzymeDesigner(GenerationConfig(checkpoint=checkpoint))
    return WorkflowBackends(
        generate_sequences=designer.generate_sequences,
        design_from_masked_sequence=designer.design_from_masked_sequence,
        predict_structures=predict_structures,
        inverse_fold_structures=inverse_fold,
        mask_many=ESMCMasker().mask_many,
        predict_kcat=predict_kcat,
        predict_km=predict_km,
        predict_pppl=predict_pppl,
        predict_ppl=predict_ppl,
    )
