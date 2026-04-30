import BroadLawKernel
import EmpiricalCertificateData

namespace BroadLaw
namespace CertificateConsistency

open BroadLawCertData
open EmpiricalCertificates

/- Lean-side numeric consistency over imported certificate constants. -/

theorem lemma11_count_positive : a1MissingCounterexamplesN > 0 := by
  native_decide

theorem lemma12_count_positive : a4MissingCounterexamplesN > 0 := by
  native_decide

theorem lemma11_count_bounded : a1MissingCounterexamplesN ≤ admissibleDomainN := by
  native_decide

theorem lemma12_count_bounded : a4MissingCounterexamplesN ≤ admissibleDomainN := by
  native_decide

theorem sigma_alpha_samples_positive : sigmaAlphaSamplesN > 0 := by
  native_decide

theorem mixed_bnb_preserve_bounded : mixedBnbPreserve ≤ mixedBnbTotal := by
  native_decide

theorem mixed_bnnb_preserve_bounded : mixedBnnbPreserve ≤ mixedBnnbTotal := by
  native_decide

theorem mixed_bnb_totals_positive : mixedBnbTotal > 0 /\ mixedBnbPreserve > 0 := by
  native_decide

theorem mixed_bnnb_totals_positive : mixedBnnbTotal > 0 /\ mixedBnnbPreserve > 0 := by
  native_decide

/- Witness-linked support consistency where possible:
   existence witnesses imply nonzero counterexample counts in imported summary. -/

theorem lemma11_witness_consistent_with_counts :
    (∃ t : Transition, Adm t /\ A4 t /\ ¬ A1 t) /\ a1MissingCounterexamplesN > 0 := by
  exact ⟨lemma11_counterexample_exists, lemma11_count_positive⟩

theorem lemma12_witness_consistent_with_counts :
    (∃ t : Transition, Adm t /\ A1 t /\ ¬ A4 t) /\ a4MissingCounterexamplesN > 0 := by
  exact ⟨lemma12_counterexample_exists, lemma12_count_positive⟩

theorem imported_summary_internal_consistency :
    a1MissingCounterexamplesN ≤ admissibleDomainN /\
    a4MissingCounterexamplesN ≤ admissibleDomainN /\
    mixedBnbPreserve ≤ mixedBnbTotal /\
    mixedBnnbPreserve ≤ mixedBnnbTotal := by
  exact ⟨
    lemma11_count_bounded,
    lemma12_count_bounded,
    mixed_bnb_preserve_bounded,
    mixed_bnnb_preserve_bounded
  ⟩

/- Guard-globality counterexample shapes in the abstract kernel:
   Core can hold even when a specific guard is dropped. -/

def coreNoRootWitness : Transition := {
  src := { isProdRoot := false }
  dst := { isProdRoot := false }
  op := OpTag.other "synthetic_no_root"
  δ := { dhp := -1, dlt := 0, dlp := 0, dln := 0, dlayer := 0 }
}

def coreNoLayerWitness : Transition := {
  src := { isProdRoot := true }
  dst := { isProdRoot := true }
  op := OpTag.other "synthetic_no_layer"
  δ := { dhp := -1, dlt := 0, dlp := 0, dln := 0, dlayer := 1 }
}

theorem core_without_rootadm_exists : ∃ t : Transition, Core t /\ ¬ RootAdm t := by
  refine ⟨coreNoRootWitness, ?_⟩
  simp [coreNoRootWitness, Core, A1, A4, RootAdm, prodRoot, measure]

theorem core_without_layeradm_exists : ∃ t : Transition, Core t /\ ¬ LayerAdm t := by
  refine ⟨coreNoLayerWitness, ?_⟩
  simp [coreNoLayerWitness, Core, A1, A4, LayerAdm, measure]

end CertificateConsistency
end BroadLaw
