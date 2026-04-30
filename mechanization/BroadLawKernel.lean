import Std
import EmpiricalCertificateData

namespace BroadLaw

/-!
Phase 1-3 mechanization starter kernel for the broad law.

- Phase 1: core object model + Core/Adm predicates + additive lemmas +
  broad-closed composition for pure broad-law paths.
- Phase 2: block-neutral inserted segments + weakened mixed-composition proposition.
- Phase 3: explicit empirical dependency boundary via assumptions/certificates.
-/

/- =========================
   Phase 1: Object Model
   ========================= -/

structure Expr where
  isProdRoot : Bool
deriving DecidableEq, Repr

inductive OpTag where
  | expMinusLog
  | other (name : String)
deriving DecidableEq, Repr

structure Delta where
  dhp : Int
  dlt : Int
  dlp : Int
  dln : Int
  dlayer : Int
deriving DecidableEq, Repr

def zeroDelta : Delta := {
  dhp := 0
  dlt := 0
  dlp := 0
  dln := 0
  dlayer := 0
}

instance : HAdd Delta Delta Delta where
  hAdd a b := {
    dhp := a.dhp + b.dhp
    dlt := a.dlt + b.dlt
    dlp := a.dlp + b.dlp
    dln := a.dln + b.dln
    dlayer := a.dlayer + b.dlayer
  }

@[simp] theorem zero_add_delta (d : Delta) : zeroDelta + d = d := by
  cases d with
  | mk dhp dlt dlp dln dlayer =>
      simp [zeroDelta, HAdd.hAdd]
      constructor
      · change (0 + dhp = dhp)
        exact Int.zero_add dhp
      constructor
      · change (0 + dlt = dlt)
        exact Int.zero_add dlt
      constructor
      · change (0 + dlp = dlp)
        exact Int.zero_add dlp
      constructor
      · change (0 + dln = dln)
        exact Int.zero_add dln
      · change (0 + dlayer = dlayer)
        exact Int.zero_add dlayer

@[simp] theorem add_zero_delta (d : Delta) : d + zeroDelta = d := by
  cases d with
  | mk dhp dlt dlp dln dlayer =>
      simp [zeroDelta, HAdd.hAdd]
      constructor
      · change (dhp + 0 = dhp)
        exact Int.add_zero dhp
      constructor
      · change (dlt + 0 = dlt)
        exact Int.add_zero dlt
      constructor
      · change (dlp + 0 = dlp)
        exact Int.add_zero dlp
      constructor
      · change (dln + 0 = dln)
        exact Int.add_zero dln
      · change (dlayer + 0 = dlayer)
        exact Int.add_zero dlayer

theorem add_assoc_delta (a b c : Delta) : (a + b) + c = a + (b + c) := by
  cases a with
  | mk ahp alt alp aln alayer =>
    cases b with
    | mk bhp blt blp bln blayer =>
      cases c with
      | mk chp clt clp cln clayer =>
          simp [HAdd.hAdd]
          constructor
          · change (ahp + bhp) + chp = ahp + (bhp + chp)
            exact Int.add_assoc ahp bhp chp
          constructor
          · change (alt + blt) + clt = alt + (blt + clt)
            exact Int.add_assoc alt blt clt
          constructor
          · change (alp + blp) + clp = alp + (blp + clp)
            exact Int.add_assoc alp blp clp
          constructor
          · change (aln + bln) + cln = aln + (bln + cln)
            exact Int.add_assoc aln bln cln
          · change (alayer + blayer) + clayer = alayer + (blayer + clayer)
            exact Int.add_assoc alayer blayer clayer

structure Transition where
  src : Expr
  dst : Expr
  op : OpTag
  δ : Delta
deriving DecidableEq, Repr

def measure (t : Transition) : Delta := t.δ

def A1 (t : Transition) : Prop := (measure t).dhp = -1
def A4 (t : Transition) : Prop :=
  (measure t).dlt = 0 /\ (measure t).dlp = 0 /\ (measure t).dln = 0
def Core (t : Transition) : Prop := A1 t /\ A4 t

def prodRoot (e : Expr) : Prop := e.isProdRoot = true
def RootAdm (t : Transition) : Prop := prodRoot t.src /\ prodRoot t.dst
def LayerAdm (t : Transition) : Prop := (measure t).dlayer = 0
def Adm (t : Transition) : Prop := RootAdm t /\ LayerAdm t
def R (t : Transition) : Prop := Adm t

def Broad (t : Transition) : Prop := R t /\ Core t

def deltaSum (xs : List Delta) : Delta := xs.foldr (· + ·) zeroDelta
def pathDelta (p : List Transition) : Delta := deltaSum (p.map measure)

@[simp] theorem deltaSum_nil : deltaSum [] = zeroDelta := rfl
@[simp] theorem deltaSum_cons (x : Delta) (xs : List Delta) :
    deltaSum (x :: xs) = x + deltaSum xs := by
  simp [deltaSum]

theorem deltaSum_append (xs ys : List Delta) :
    deltaSum (xs ++ ys) = deltaSum xs + deltaSum ys := by
  induction xs with
  | nil =>
      simpa [deltaSum] using (zero_add_delta (deltaSum ys)).symm
  | cons x xs ih =>
      calc
        deltaSum ((x :: xs) ++ ys)
            = x + deltaSum (xs ++ ys) := by simp [deltaSum]
        _ = x + (deltaSum xs + deltaSum ys) := by simpa using congrArg (fun d => x + d) ih
        _ = (x + deltaSum xs) + deltaSum ys := by simpa using (add_assoc_delta x (deltaSum xs) (deltaSum ys)).symm
        _ = deltaSum (x :: xs) + deltaSum ys := by simp [deltaSum]

theorem pathDelta_append (p q : List Transition) :
    pathDelta (p ++ q) = pathDelta p + pathDelta q := by
  simp [pathDelta, List.map_append, deltaSum_append]

def BroadPath (p : List Transition) : Prop := ∀ t, t ∈ p -> Broad t

theorem broadPath_head_sum (p : List Transition) (hp : BroadPath p) :
    (pathDelta p).dhp = -(Int.ofNat p.length) := by
  induction p with
  | nil =>
      simp [pathDelta, deltaSum, zeroDelta]
  | cons t ts ih =>
      have hBroadHead : Broad t := hp t (by simp)
      have hBroadTail : BroadPath ts := by
        intro u hu
        exact hp u (by simp [hu])
      have hTail : (pathDelta ts).dhp = -(Int.ofNat ts.length) := ih hBroadTail
      have hHead : (measure t).dhp = -1 := hBroadHead.2.1
      have hNegSucc :
          -1 + (-(Int.ofNat ts.length)) = -(Int.ofNat ts.length + 1) := by
        calc
          -1 + (-(Int.ofNat ts.length))
              = (-(Int.ofNat ts.length)) + (-1) := by simp [Int.add_comm]
          _ = -(Int.ofNat ts.length + 1) := by
            have hNegAdd : -(Int.ofNat ts.length + 1) = (-(Int.ofNat ts.length)) + (-1) := by
              simpa [Int.neg_add]
            exact hNegAdd.symm
      have hLen : Int.ofNat (List.length (t :: ts)) = Int.ofNat ts.length + 1 := by
        simp
      calc
        (pathDelta (t :: ts)).dhp
            = (measure t).dhp + (pathDelta ts).dhp := by rfl
        _ = -1 + (-(Int.ofNat ts.length)) := by simpa [hHead, hTail]
        _ = -(Int.ofNat ts.length + 1) := hNegSucc
        _ = -(Int.ofNat (List.length (t :: ts))) := by simpa [hLen]

theorem broadPath_dlt_zero (p : List Transition) (hp : BroadPath p) :
    (pathDelta p).dlt = 0 := by
  induction p with
  | nil =>
      simp [pathDelta, deltaSum, zeroDelta]
  | cons t ts ih =>
      have hBroadHead : Broad t := hp t (by simp)
      have hBroadTail : BroadPath ts := by
        intro u hu
        exact hp u (by simp [hu])
      have hTail : (pathDelta ts).dlt = 0 := ih hBroadTail
      have hHead : (measure t).dlt = 0 := hBroadHead.2.2.1
      calc
        (pathDelta (t :: ts)).dlt
            = (measure t).dlt + (pathDelta ts).dlt := by rfl
        _ = 0 + 0 := by simpa [hHead, hTail]
        _ = 0 := by simp

theorem broadPath_dlp_zero (p : List Transition) (hp : BroadPath p) :
    (pathDelta p).dlp = 0 := by
  induction p with
  | nil =>
      simp [pathDelta, deltaSum, zeroDelta]
  | cons t ts ih =>
      have hBroadHead : Broad t := hp t (by simp)
      have hBroadTail : BroadPath ts := by
        intro u hu
        exact hp u (by simp [hu])
      have hTail : (pathDelta ts).dlp = 0 := ih hBroadTail
      have hHead : (measure t).dlp = 0 := hBroadHead.2.2.2.1
      calc
        (pathDelta (t :: ts)).dlp
            = (measure t).dlp + (pathDelta ts).dlp := by rfl
        _ = 0 + 0 := by simpa [hHead, hTail]
        _ = 0 := by simp

theorem broadPath_dln_zero (p : List Transition) (hp : BroadPath p) :
    (pathDelta p).dln = 0 := by
  induction p with
  | nil =>
      simp [pathDelta, deltaSum, zeroDelta]
  | cons t ts ih =>
      have hBroadHead : Broad t := hp t (by simp)
      have hBroadTail : BroadPath ts := by
        intro u hu
        exact hp u (by simp [hu])
      have hTail : (pathDelta ts).dln = 0 := ih hBroadTail
      have hHead : (measure t).dln = 0 := hBroadHead.2.2.2.2
      calc
        (pathDelta (t :: ts)).dln
            = (measure t).dln + (pathDelta ts).dln := by rfl
        _ = 0 + 0 := by simpa [hHead, hTail]
        _ = 0 := by simp

theorem broadClosedComposition (p : List Transition) (hp : BroadPath p) :
    (pathDelta p).dhp = -(Int.ofNat p.length) /\
    (pathDelta p).dlt = 0 /\
    (pathDelta p).dlp = 0 /\
    (pathDelta p).dln = 0 := by
  exact ⟨
    broadPath_head_sum p hp,
    broadPath_dlt_zero p hp,
    broadPath_dlp_zero p hp,
    broadPath_dln_zero p hp
  ⟩

/- =========================
   Phase 2: Mixed Composition
   ========================= -/

def BlockNeutral (M : List Transition) : Prop :=
  (pathDelta M).dhp = 0 /\
  (pathDelta M).dlt = 0 /\
  (pathDelta M).dlp = 0 /\
  (pathDelta M).dln = 0

def AnchoredMixedPath (anchors : List Transition) (blocks : List (List Transition)) : Prop :=
  anchors.length = blocks.length + 1

def blocksDelta (blocks : List (List Transition)) : Delta := deltaSum (blocks.map pathDelta)
def mixedDelta (anchors : List Transition) (blocks : List (List Transition)) : Delta :=
  pathDelta anchors + blocksDelta blocks

def AllBlockNeutral (blocks : List (List Transition)) : Prop :=
  ∀ M, M ∈ blocks -> BlockNeutral M

theorem blocksDelta_dhp_zero (blocks : List (List Transition))
    (hb : AllBlockNeutral blocks) :
    (blocksDelta blocks).dhp = 0 := by
  induction blocks with
  | nil =>
      simp [blocksDelta, deltaSum, zeroDelta]
  | cons M Ms ih =>
      have hM : BlockNeutral M := hb M (by simp)
      have hMs : AllBlockNeutral Ms := by
        intro N hN
        exact hb N (by simp [hN])
      have ih' : (blocksDelta Ms).dhp = 0 := ih hMs
      have hMdhp : (pathDelta M).dhp = 0 := hM.1
      calc
        (blocksDelta (M :: Ms)).dhp
            = (pathDelta M).dhp + (blocksDelta Ms).dhp := by rfl
        _ = 0 + 0 := by simpa [hMdhp, ih']
        _ = 0 := by simp

theorem blocksDelta_dlt_zero (blocks : List (List Transition))
    (hb : AllBlockNeutral blocks) :
    (blocksDelta blocks).dlt = 0 := by
  induction blocks with
  | nil =>
      simp [blocksDelta, deltaSum, zeroDelta]
  | cons M Ms ih =>
      have hM : BlockNeutral M := hb M (by simp)
      have hMs : AllBlockNeutral Ms := by
        intro N hN
        exact hb N (by simp [hN])
      have ih' : (blocksDelta Ms).dlt = 0 := ih hMs
      have hMdlt : (pathDelta M).dlt = 0 := hM.2.1
      calc
        (blocksDelta (M :: Ms)).dlt
            = (pathDelta M).dlt + (blocksDelta Ms).dlt := by rfl
        _ = 0 + 0 := by simpa [hMdlt, ih']
        _ = 0 := by simp

theorem blocksDelta_dlp_zero (blocks : List (List Transition))
    (hb : AllBlockNeutral blocks) :
    (blocksDelta blocks).dlp = 0 := by
  induction blocks with
  | nil =>
      simp [blocksDelta, deltaSum, zeroDelta]
  | cons M Ms ih =>
      have hM : BlockNeutral M := hb M (by simp)
      have hMs : AllBlockNeutral Ms := by
        intro N hN
        exact hb N (by simp [hN])
      have ih' : (blocksDelta Ms).dlp = 0 := ih hMs
      have hMdlp : (pathDelta M).dlp = 0 := hM.2.2.1
      calc
        (blocksDelta (M :: Ms)).dlp
            = (pathDelta M).dlp + (blocksDelta Ms).dlp := by rfl
        _ = 0 + 0 := by simpa [hMdlp, ih']
        _ = 0 := by simp

theorem blocksDelta_dln_zero (blocks : List (List Transition))
    (hb : AllBlockNeutral blocks) :
    (blocksDelta blocks).dln = 0 := by
  induction blocks with
  | nil =>
      simp [blocksDelta, deltaSum, zeroDelta]
  | cons M Ms ih =>
      have hM : BlockNeutral M := hb M (by simp)
      have hMs : AllBlockNeutral Ms := by
        intro N hN
        exact hb N (by simp [hN])
      have ih' : (blocksDelta Ms).dln = 0 := ih hMs
      have hMdln : (pathDelta M).dln = 0 := hM.2.2.2
      calc
        (blocksDelta (M :: Ms)).dln
            = (pathDelta M).dln + (blocksDelta Ms).dln := by rfl
        _ = 0 + 0 := by simpa [hMdln, ih']
        _ = 0 := by simp

theorem weakenedMixedComposition
    (anchors : List Transition)
    (blocks : List (List Transition))
    (hshape : AnchoredMixedPath anchors blocks)
    (ha : BroadPath anchors)
    (hb : AllBlockNeutral blocks) :
    (mixedDelta anchors blocks).dhp = -(Int.ofNat anchors.length) /\
    (mixedDelta anchors blocks).dlt = 0 /\
    (mixedDelta anchors blocks).dlp = 0 /\
    (mixedDelta anchors blocks).dln = 0 := by
  have hA := broadClosedComposition anchors ha
  have hBdhp := blocksDelta_dhp_zero blocks hb
  have hBdlt := blocksDelta_dlt_zero blocks hb
  have hBdlp := blocksDelta_dlp_zero blocks hb
  have hBdln := blocksDelta_dln_zero blocks hb
  rcases hA with ⟨hAh, hAlt, hAlp, hAln⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  ·
    calc
      (mixedDelta anchors blocks).dhp
          = (pathDelta anchors).dhp + (blocksDelta blocks).dhp := by rfl
      _ = -Int.ofNat anchors.length + 0 := by simpa [hAh, hBdhp]
      _ = -Int.ofNat anchors.length := by simp
  ·
    calc
      (mixedDelta anchors blocks).dlt
          = (pathDelta anchors).dlt + (blocksDelta blocks).dlt := by rfl
      _ = 0 + 0 := by simpa [hAlt, hBdlt]
      _ = 0 := by simp
  ·
    calc
      (mixedDelta anchors blocks).dlp
          = (pathDelta anchors).dlp + (blocksDelta blocks).dlp := by rfl
      _ = 0 + 0 := by simpa [hAlp, hBdlp]
      _ = 0 := by simp
  ·
    calc
      (mixedDelta anchors blocks).dln
          = (pathDelta anchors).dln + (blocksDelta blocks).dln := by rfl
      _ = 0 + 0 := by simpa [hAln, hBdln]
      _ = 0 := by simp

/- =========================
   Phase 3: Empirical Boundary
   ========================= -/

namespace EmpiricalCertificates

/- Imported-certificate layer:
   facts are materialized in `EmpiricalCertificateData.lean` by a validator script. -/

open BroadLawCertData

def lemma11Witness : Transition := {
  src := { isProdRoot := lemma11SrcProdRoot }
  dst := { isProdRoot := lemma11DstProdRoot }
  op := OpTag.other "certificate_witness_lemma11"
  δ := {
    dhp := lemma11Dhp
    dlt := lemma11Dlt
    dlp := lemma11Dlp
    dln := lemma11Dln
    dlayer := lemma11Dlayer
  }
}

def lemma12Witness : Transition := {
  src := { isProdRoot := lemma12SrcProdRoot }
  dst := { isProdRoot := lemma12DstProdRoot }
  op := OpTag.other "certificate_witness_lemma12"
  δ := {
    dhp := lemma12Dhp
    dlt := lemma12Dlt
    dlp := lemma12Dlp
    dln := lemma12Dln
    dlayer := lemma12Dlayer
  }
}

theorem lemma11_counterexample_exists :
  ∃ t : Transition, Adm t /\ A4 t /\ ¬ A1 t := by
  refine ⟨lemma11Witness, ?_⟩
  simp [
    lemma11Witness, Adm, RootAdm, LayerAdm, prodRoot, A1, A4, measure,
    BroadLawCertData.lemma11SrcProdRoot, BroadLawCertData.lemma11DstProdRoot,
    BroadLawCertData.lemma11Dlayer, BroadLawCertData.lemma11Dhp,
    BroadLawCertData.lemma11Dlt, BroadLawCertData.lemma11Dlp,
    BroadLawCertData.lemma11Dln
  ]

theorem lemma12_counterexample_exists :
  ∃ t : Transition, Adm t /\ A1 t /\ ¬ A4 t := by
  refine ⟨lemma12Witness, ?_⟩
  simp [
    lemma12Witness, Adm, RootAdm, LayerAdm, prodRoot, A1, A4, measure,
    BroadLawCertData.lemma12SrcProdRoot, BroadLawCertData.lemma12DstProdRoot,
    BroadLawCertData.lemma12Dlayer, BroadLawCertData.lemma12Dhp,
    BroadLawCertData.lemma12Dlt, BroadLawCertData.lemma12Dlp,
    BroadLawCertData.lemma12Dln
  ]

theorem lemma11_counts :
  ∃ nAdm nViol : Nat, nAdm = 92983 /\ nViol = 11849 := by
  refine ⟨admissibleDomainN, a1MissingCounterexamplesN, ?_, ?_⟩
  · rfl
  · rfl

theorem lemma12_counts :
  ∃ nViol : Nat, nViol = 67439 := by
  refine ⟨a4MissingCounterexamplesN, ?_⟩
  rfl

theorem sigmaAlpha_sample_closure :
  ∃ nSamples : Nat, nSamples = 20 := by
  refine ⟨sigmaAlphaSamplesN, ?_⟩
  rfl

theorem mixedPath_BNB_support :
  ∃ nTotal nPreserve : Nat, nTotal = 33188 /\ nPreserve = 10707 := by
  refine ⟨mixedBnbTotal, mixedBnbPreserve, ?_, ?_⟩
  · rfl
  · rfl

theorem mixedPath_BNNB_support :
  ∃ nTotal nPreserve : Nat, nTotal = 94926 /\ nPreserve = 9965 := by
  refine ⟨mixedBnnbTotal, mixedBnnbPreserve, ?_, ?_⟩
  · rfl
  · rfl

end EmpiricalCertificates

end BroadLaw
