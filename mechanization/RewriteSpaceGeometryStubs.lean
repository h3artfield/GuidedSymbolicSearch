import BroadLawKernel
import EMLBasinLedgerData

namespace BroadLaw
namespace RewriteSpace

inductive ClaimStatus where
  | provedInLean
  | certificateBacked
  | open
deriving DecidableEq, Repr

structure CandidateTag where
  candidate : String
  status : ClaimStatus
  scope : String
deriving Repr

def C1_tags : List CandidateTag := [
  { candidate := "C1", status := ClaimStatus.certificateBacked, scope := "objective split on wider/deeper benchmark" },
  { candidate := "C1", status := ClaimStatus.open, scope := "global optimality over unbounded rewrite space" }
]

def B1_tags : List CandidateTag := [
  { candidate := "B1", status := ClaimStatus.certificateBacked, scope := "finite basin decomposition H1 + R1..R5 in tested regime" },
  { candidate := "B1", status := ClaimStatus.open, scope := "threshold-free and asymptotic basin completeness" }
]

def L1_tags : List CandidateTag := [
  { candidate := "L1", status := ClaimStatus.provedInLean, scope := "core path composition for Broad transitions" },
  { candidate := "L1", status := ClaimStatus.certificateBacked, scope := "core-plus-gates empirical support and nesting checks" },
  { candidate := "L1", status := ClaimStatus.open, scope := "minimal complete law basis over all schema families" }
]

def G1_tags : List CandidateTag := [
  { candidate := "G1", status := ClaimStatus.certificateBacked, scope := "controller-induced contraction metrics on held-out pool" },
  { candidate := "G1", status := ClaimStatus.open, scope := "semantic proof of contraction without empirical certificates" }
]

/- C1: bi-objective endpoint theorem candidate -/
def C1 : Prop :=
  EMLBasinLedgerData.h1BestCanonicalNotReadable = true

theorem C1_certificate_backed : C1 := by
  simp [C1, EMLBasinLedgerData.h1BestCanonicalNotReadable]

/- B1: finite basin decomposition theorem candidate -/
def B1 : Prop :=
  EMLBasinLedgerData.basinCountTargetMet = true

theorem B1_certificate_backed : B1 := by
  simp [B1, EMLBasinLedgerData.basinCountTargetMet]

/- L1: core-plus-gates law basis theorem candidate -/
def L1_core_component : Prop :=
  ∀ p : List Transition, BroadPath p ->
    (pathDelta p).dhp = -(Int.ofNat p.length) /\
    (pathDelta p).dlt = 0 /\
    (pathDelta p).dlp = 0 /\
    (pathDelta p).dln = 0

theorem L1_core_component_proved : L1_core_component := by
  intro p hp
  exact broadClosedComposition p hp

def L1_gate_component : Prop :=
  EMLBasinLedgerData.objectiveSeparationPersists = true

theorem L1_gate_component_certificate_backed : L1_gate_component := by
  simp [L1_gate_component, EMLBasinLedgerData.objectiveSeparationPersists]

/- G1: controller-induced geometric contraction theorem candidate -/
def G1 : Prop :=
  EMLBasinLedgerData.contractionStableDirection = true

theorem G1_certificate_backed : G1 := by
  simp [G1, EMLBasinLedgerData.contractionStableDirection]

/- Optional consistency theorem over imported basin certificate constants. -/
theorem basin_ledger_internal_consistency :
    EMLBasinLedgerData.rClusterCount = 5 /\
    EMLBasinLedgerData.robustAttractorsN = 0 /\
    EMLBasinLedgerData.robustSchemasN = 0 := by
  simp [
    EMLBasinLedgerData.rClusterCount,
    EMLBasinLedgerData.robustAttractorsN,
    EMLBasinLedgerData.robustSchemasN
  ]

end RewriteSpace
end BroadLaw
