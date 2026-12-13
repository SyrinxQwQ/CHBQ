#!/usr/bin/env python3
"""Compile certified open-stem braids into involutory van Kampen relators.

The convention is fixed geometrically, not chosen by a finite-group fit:
w=(1+5i/4)u, basepoint below the punctures, upward cuts, positive crossing
has the left strand pass below the right one. Endpoint-to-source pullback
is (a,b)->(a^-1 b a,a); all meridians are involutions in this program.
The braid is traversed in recorded chronological order; pairs are 1-based.
"""

from pathlib import Path
from collections import Counter
import json, argparse, time

D = Path(__file__).resolve().parent


def reduce_word(word):
    out = []
    for x in word:
        if out and out[-1] == x:
            out.pop()
        else:
            out.append(x)
    return out


def cyc(word):
    word = reduce_word(word)
    i = 0
    j = len(word)
    while j - i > 1 and word[i] == word[j - 1]:
        i += 1
        j -= 1
    return word[i:j]


def partial_records(s):
    a = s.find("[", s.index('"branches"')) + 1
    dec = json.JSONDecoder()
    out = []
    while a < len(s):
        while a < len(s) and s[a] in " \n\r\t,":
            a += 1
        try:
            r, a1 = dec.raw_decode(s, a)
        except json.JSONDecodeError:
            break
        out.append(r)
        a = a1
    return out


def compile_branch(branch, n):
    words = [[i] for i in range(1, n + 1)]
    for k in branch["braid"]:
        i = abs(k) - 1
        a, b = words[i], words[i + 1]
        if k > 0:
            words[i], words[i + 1] = reduce_word(a + b + a), a
        else:
            words[i], words[i + 1] = b, reduce_word(b + a + b)
    i, j = branch["adjacent_pair"]
    assert j == i + 1 and 1 <= i < n
    A, B = words[i - 1], words[j - 1]
    assert reduce_word(A + A) == [] and reduce_word(B + B) == []
    rel = cyc((A + B) * branch["exponent"])
    return {
        "branch": branch["id"],
        "exponent": branch["exponent"],
        "pulled_pair": [A, B],
        "relator": rel,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--label", default="fiber")
    ap.add_argument("--degree", type=int)
    ap.add_argument("--projective-fiber", action="store_true")
    args = ap.parse_args()
    start = time.monotonic()
    p = Path(args.input)
    raw = p.read_text()
    try:
        source = json.loads(raw)
        records = source["branches"]
        verified = source.get("verified", False)
    except json.JSONDecodeError:
        if not args.allow_partial:
            raise
        records = partial_records(raw)
        verified = all(b.get("certified", False) for b in records) and '"preview_only":false' in raw
        source = {}
    assert records and len({b["id"] for b in records}) == len(records)
    n = args.degree or source.get("fiber_degree")
    assert isinstance(n, int) and n >= 2
    compiled = [compile_branch(b, n) for b in records]
    rels = (
        [[i, i] for i in range(1, n + 1)]
        + ([list(range(1, n + 1))] if args.projective_fiber else [])
        + [b["relator"] for b in compiled if b["relator"]]
    )
    out = {
        "verified_geometric_source": verified,
        "presentation_only": True,
        "input": str(p),
        "generators": n,
        "involution_generators": list(range(1, n + 1)),
        "no_unproved_center_or_parity_relation_added": True,
        "projective_fiber_relation_added": args.projective_fiber,
        "projective_fiber_relation": list(range(1, n + 1)) if args.projective_fiber else None,
        "convention": "positive (a,b)->(aba,a), negative (a,b)->(b,bab), chronological order, adjacent indices1-based",
        "branch_count": len(records),
        "branch_type_counts": dict(Counter(b["exponent"] for b in records)),
        "compiled_branches": compiled,
        "relators": rels,
        "seconds": time.monotonic() - start,
    }
    pivots = {}
    for w in rels:
        mask = 0
        for x in w:
            mask ^= 1 << (x - 1)
        while mask:
            bit = mask.bit_length() - 1
            if bit in pivots:
                mask ^= pivots[bit]
            else:
                pivots[bit] = mask
                break
    out["F2_abelianization_dimension"] = n - len(pivots)
    outp = D / (args.label + "_relators.json")
    outp.write_text(json.dumps(out, indent=2) + "\n")
    gapout = D / (args.label + "_tietze.json")
    # GAP list literals are valid JSON after String output below; associator
    # generators are serialized as signed LetterRepAssocWord integer lists.
    gap = (
        """SetInfoLevel(InfoWarning,0);;
f:=FreeGroup("""
        + str(n)
        + """);; x:=GeneratorsOfGroup(f);;
integerrels:="""
        + json.dumps(rels, separators=(",", ":"))
        + """;;
rels:=List(integerrels,w->Product(w,j->x[j]));;
g:=f/rels;;
p:=PresentationFpGroup(g,0);;
TzInitGeneratorImages(p);;
TzOptions(p).printLevel:=1;;
Print("BEGIN ",Length(GeneratorsOfPresentation(p))," ",Length(RelatorsOfFpGroup(g)),"\\n");
TzGoGo(p);;
h:=FpGroupPresentation(p);;
pgens:=GeneratorsOfPresentation(p);; hgens:=FreeGeneratorsOfFpGroup(h);;
data:=Concatenation("{\\\"generators\\\":",String(Length(GeneratorsOfGroup(h))),
",\\\"relators\\\":",String(List(RelatorsOfFpGroup(h),LetterRepAssocWord)),
",\\\"old_generator_images\\\":",String(List(TzImagesOldGens(p),w->LetterRepAssocWord(MappedWord(w,pgens,hgens)))),
",\\\"new_generator_preimages\\\":",String(List(TzPreImagesNewGens(p),LetterRepAssocWord)),"}\\n");;
outstream:=OutputTextFile("""
        + json.dumps(str(gapout))
        + """,false);;
SetPrintFormattingStatus(outstream,false);;
PrintTo(outstream,data);; CloseStream(outstream);;
Print("DONE ",Length(GeneratorsOfGroup(h))," ",Length(RelatorsOfFpGroup(h)),"\\n");
QUIT;
"""
    )
    gp = D / (args.label + "_tietze.g")
    gp.write_text(gap)
    print(
        {
            "source_verified": verified,
            "branches": len(records),
            "types": out["branch_type_counts"],
            "relators": len(rels),
            "total_length": sum(map(len, rels)),
            "maximum_length": max(map(len, rels)),
            "gap_script": str(gp),
            "seconds": out["seconds"],
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
