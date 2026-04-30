import Std

namespace BroadLaw
namespace RewriteSemantics

inductive Expr where
  | var : Nat -> Expr
  | exp : Expr -> Expr
  | log : Expr -> Expr
  | sub : Expr -> Expr -> Expr
  | div : Expr -> Expr -> Expr
  | p : Expr -> Expr -> Expr
deriving DecidableEq, Repr

def isPRoot : Expr -> Bool
  | Expr.p _ _ => true
  | _ => false

def rootAdm (src dst : Expr) : Prop := isPRoot src = true /\ isPRoot dst = true

def headCountP : Expr -> Int
  | Expr.var _ => 0
  | Expr.exp e => headCountP e
  | Expr.log e => headCountP e
  | Expr.sub a b => headCountP a + headCountP b
  | Expr.div a b => headCountP a + headCountP b
  | Expr.p a b => 1 + headCountP a + headCountP b

def addPair (x y : Int × Int) : Int × Int := (x.1 + y.1, x.2 + y.2)

def countLogsSigned : Bool -> Expr -> Int × Int
  | _, Expr.var _ => (0, 0)
  | sign, Expr.exp e => countLogsSigned sign e
  | sign, Expr.log e =>
      let c := countLogsSigned sign e
      if sign then (c.1 + 1, c.2) else (c.1, c.2 + 1)
  | sign, Expr.sub a b =>
      addPair (countLogsSigned sign a) (countLogsSigned (!sign) b)
  | sign, Expr.div a b =>
      addPair (countLogsSigned sign a) (countLogsSigned sign b)
  | sign, Expr.p a b =>
      addPair (countLogsSigned sign a) (countLogsSigned sign b)

def posLogCount (e : Expr) : Int := (countLogsSigned true e).1
def negLogCount (e : Expr) : Int := (countLogsSigned true e).2
def totalLogCount (e : Expr) : Int := posLogCount e + negLogCount e

def deltaHeadCountP (src dst : Expr) : Int := headCountP dst - headCountP src
def deltaPosLogCount (src dst : Expr) : Int := posLogCount dst - posLogCount src
def deltaNegLogCount (src dst : Expr) : Int := negLogCount dst - negLogCount src
def deltaTotalLogCount (src dst : Expr) : Int := totalLogCount dst - totalLogCount src

def A1 (src dst : Expr) : Prop := deltaHeadCountP src dst = -1
def A4 (src dst : Expr) : Prop :=
  deltaTotalLogCount src dst = 0 /\
  deltaPosLogCount src dst = 0 /\
  deltaNegLogCount src dst = 0

theorem one_plus_x_sub_one_plus_one_plus_x (x : Int) :
    1 + x - (1 + (1 + x)) = -1 := by
  have hx : x + (-(x + 2)) = -2 := by
    have hneg : -(x + 2) = (-x) + (-2) := by
      simpa [Int.neg_add]
    calc
      x + (-(x + 2))
          = x + ((-x) + (-2)) := by simpa [hneg]
      _ = (x + (-x)) + (-2) := by simp [Int.add_assoc]
      _ = 0 + (-2) := by
            have hcancel : x + (-x) = 0 := by exact Int.add_right_neg x
            simpa [hcancel]
      _ = -2 := by simp
  calc
    1 + x - (1 + (1 + x))
        = (x + (-(x + 2))) + 1 := by
            simp [Int.sub_eq_add_neg, Int.add_assoc, Int.add_left_comm, Int.add_comm]
    _ = -2 + 1 := by simpa [hx]
    _ = -1 := by simp

/- Local rewrite semantics of the ExpMinusLog/product-head compression move. -/
inductive ExpMinusLogCompression : Expr -> Expr -> Prop where
  | mk (a u v w : Expr) :
      ExpMinusLogCompression
        (Expr.p a (Expr.p (Expr.sub (Expr.exp u) (Expr.log v)) w))
        (Expr.p a (Expr.sub (Expr.div (Expr.exp (Expr.exp u)) w) (Expr.log v)))

/- Forward theorem: rewrite semantics imply delta invariants (A1+A4), rather than assuming them. -/
theorem expMinusLogCompression_implies_A1_A4
    (src dst : Expr)
    (h : ExpMinusLogCompression src dst) :
    rootAdm src dst /\ A1 src dst /\ A4 src dst := by
  cases h with
  | mk a u v w =>
      constructor
      · simp [rootAdm, isPRoot]
      constructor
      ·
        simp [A1, deltaHeadCountP, headCountP, Int.add_assoc, Int.add_comm, Int.add_left_comm,
          one_plus_x_sub_one_plus_one_plus_x]
      · simp [A4, deltaTotalLogCount, deltaPosLogCount, deltaNegLogCount, totalLogCount,
          posLogCount, negLogCount, countLogsSigned, addPair, Int.add_assoc, Int.add_comm, Int.add_left_comm]

/- Converse attempt setup:
   A broader local compression relation can satisfy Adm+A1+A4 without being ExpMinusLogCompression. -/
inductive ProductHeadCompressionGeneral : Expr -> Expr -> Prop where
  | mk (a x v w : Expr) :
      ProductHeadCompressionGeneral
        (Expr.p a (Expr.p (Expr.sub x (Expr.log v)) w))
        (Expr.p a (Expr.sub (Expr.div x w) (Expr.log v)))

def fpSrc : Expr := Expr.p (Expr.var 10) (Expr.p (Expr.sub (Expr.var 0) (Expr.log (Expr.var 1))) (Expr.var 2))
def fpDst : Expr := Expr.p (Expr.var 10) (Expr.sub (Expr.div (Expr.var 0) (Expr.var 2)) (Expr.log (Expr.var 1)))

theorem fp_general_rule_holds : ProductHeadCompressionGeneral fpSrc fpDst := by
  exact ProductHeadCompressionGeneral.mk (Expr.var 10) (Expr.var 0) (Expr.var 1) (Expr.var 2)

theorem fp_not_expminuslog_rule : ¬ ExpMinusLogCompression fpSrc fpDst := by
  intro h
  cases h

theorem converse_false_positive_exists :
    ∃ src dst,
      rootAdm src dst /\ A1 src dst /\ A4 src dst /\
      ProductHeadCompressionGeneral src dst /\ ¬ ExpMinusLogCompression src dst := by
  refine ⟨fpSrc, fpDst, ?_⟩
  constructor
  · simp [rootAdm, fpSrc, fpDst, isPRoot]
  constructor
  · simp [A1, deltaHeadCountP, headCountP, fpSrc, fpDst]
  constructor
  · simp [A4, deltaTotalLogCount, deltaPosLogCount, deltaNegLogCount, totalLogCount,
      posLogCount, negLogCount, countLogsSigned, addPair, fpSrc, fpDst]
  constructor
  · exact fp_general_rule_holds
  · exact fp_not_expminuslog_rule

end RewriteSemantics
end BroadLaw
