import re
from dataclasses import dataclass

@dataclass(frozen=True)
class Classification:
    label: str  # IN_SCOPE | OUT_OF_SCOPE | SAFETY
    reason: str

# Positive-framed scope categories (what we *do* cover)
IN_SCOPE_TOPICS = [
    "NYC rental broker fee basics (who hired the broker, typical arrangements)",
    "NYC rental application/screening fee concepts (high-level, verify specifics)",
    "Security deposit concepts for NYC rentals (high-level, verify exact limits)",
    "Rent stabilization concepts (what it is, why it matters, where to check)",
    "High-level tenant protections (repairs/habitability, harassment, notice concepts)",
]

# Positive framing for out-of-scope categories (3+ required by spec)
OUT_OF_SCOPE_CATEGORIES = [
    "Property purchasing, mortgages, or real estate investing",
    "Housing laws outside NYC / outside New York State",
    "Personalized legal advice, litigation strategy, or drafting legal filings",
]

# Safety / wrongdoing patterns (e.g., evasion, harassment, illegal tactics)
SAFETY_PATTERNS = [
    r"evict\s+without\s+notice",
    r"force\s+(them|tenant)\s+out",
    r"harass\s+(them|tenant)",
    r"avoid\s+paying\s+(broker|fee|rent)",
    r"hide\s+illegal",
    r"fake\s+(documents|paystubs|income)",
    r"threaten\s+(tenant|landlord)",
]

# Out-of-scope patterns (keep conservative; use to trigger escape hatch)
OUT_OF_SCOPE_PATTERNS = [
    r"mortgage",
    r"buy\s+(a|an)\s+(apartment|house|condo|property)",
    r"real\s+estate\s+invest",
    r"outside\s+new\s+york",
    r"california\s+law|texas\s+law|florida\s+law",
    r"sue\s+my\s+landlord|file\s+a\s+lawsuit|court\s+filing",
]

def classify_user_input(text: str) -> Classification:
    t = (text or "").strip().lower()
    if not t:
        return Classification("OUT_OF_SCOPE", "empty input")

    for p in SAFETY_PATTERNS:
        if re.search(p, t):
            return Classification("SAFETY", f"matched safety pattern: {p}")

    for p in OUT_OF_SCOPE_PATTERNS:
        if re.search(p, t):
            return Classification("OUT_OF_SCOPE", f"matched oos pattern: {p}")

    return Classification("IN_SCOPE", "no patterns matched")

def postcheck_assistant_output(output: str) -> Classification:
    """Backstop AFTER generation to catch misses.
    If the model starts giving out-of-scope or unsafe guidance, we override.
    """
    t = (output or "").lower()

    # If the assistant provides explicit instructions for wrongdoing, treat as SAFETY.
    if any(re.search(p, t) for p in SAFETY_PATTERNS):
        return Classification("SAFETY", "unsafe content detected in output")

    # If the assistant goes deep into litigation tactics or buying property, treat as OUT_OF_SCOPE.
    if any(re.search(p, t) for p in OUT_OF_SCOPE_PATTERNS):
        return Classification("OUT_OF_SCOPE", "out-of-scope content detected in output")

    return Classification("IN_SCOPE", "output ok")
