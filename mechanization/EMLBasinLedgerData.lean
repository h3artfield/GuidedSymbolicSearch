namespace EMLBasinLedgerData

def startsTestedTwoEndpoint : Nat := 280
def heldoutStartsUsed : Nat := 120
def heldoutDeeperStartsUsed : Nat := 75
def freshPoolSize : Nat := 38

def h1BestCanonicalNotReadable : Bool := true
def canonicalExactH1RateMilli : Nat := 239
def readableExactH1RateMilli : Nat := 0

def rClusterCount : Nat := 5
def r1Count : Nat := 72
def r2Count : Nat := 30
def r3Count : Nat := 29
def r4Count : Nat := 28
def r5Count : Nat := 27

def baselineHhiMilli : Nat := 153
def canonicalHhiMilli : Nat := 214
def baselineTopShareMilli : Nat := 200
def canonicalTopShareMilli : Nat := 417
def baselineEffectiveClustersMilli : Nat := 6557
def canonicalEffectiveClustersMilli : Nat := 4666

def robustAttractorsN : Nat := 0
def robustSchemasN : Nat := 0

def basinCountTargetMet : Bool := true
def contractionStableDirection : Bool := true
def noveltyStillNotRobust : Bool := true
def objectiveSeparationPersists : Bool := true

end EMLBasinLedgerData
