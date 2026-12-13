#!/usr/bin/env python3
import json, argparse
from pathlib import Path

D = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("--label", required=True)
ap.add_argument("--keep-generators", action="store_true")
ap.add_argument("--length-limit", type=int, default=25000)
ap.add_argument("--passes", type=int, default=30)
args = ap.parse_args()
a = json.loads(Path(args.input).read_text())
gens = a["generators"]
gens = list(range(1, gens + 1)) if isinstance(gens, int) else gens
idx = {x: i + 1 for i, x in enumerate(gens)}
invol = a.get("involution_generators", [])  # Never impose a square on an undeclared generator
rels = [[idx[abs(x)] * (1 if x > 0 else -1) for x in w] for w in a["relators"]] + [
    [idx[i], idx[i]] for i in invol
]
n = len(gens)
out = D / (args.label + ".json")
s = """SetInfoLevel(InfoWarning,0);;
f:=FreeGroup(%d);; x:=GeneratorsOfGroup(f);;
integerrels:=%s;;
g:=f/List(integerrels,w->Product(w,j->x[AbsInt(j)]^SignInt(j)));;
p:=PresentationFpGroup(g,0);;TzInitGeneratorImages(p);;
TzOptions(p).printLevel:=1;;TzOptions(p).lengthLimit:=%d;;
TzOptions(p).generatorsLimit:=%d;;
TzOptions(p).eliminationsLimit:=1;;
Print("START\\n");
for i in [1..%d] do
 TzSearch(p);;TzSearchEqual(p);;TzSearch(p);;
 TzEliminateGens(p);;TzPrintStatus(p);;
od;
h:=FpGroupPresentation(p);;pgens:=GeneratorsOfPresentation(p);;hgens:=FreeGeneratorsOfFpGroup(h);;
data:=Concatenation("{\\\"generators\\\":",String(Length(hgens)),",\\\"relators\\\":",String(List(RelatorsOfFpGroup(h),LetterRepAssocWord)),",\\\"old_generator_images\\\":",String(List(TzImagesOldGens(p),w->LetterRepAssocWord(MappedWord(w,pgens,hgens)))),",\\\"new_generator_preimages\\\":",String(List(TzPreImagesNewGens(p),LetterRepAssocWord)),"}\\n");;
outstream:=OutputTextFile(%s,false);;SetPrintFormattingStatus(outstream,false);;PrintTo(outstream,data);;CloseStream(outstream);;
Print("DONE\\n");QUIT;
""" % (
    n,
    json.dumps(rels, separators=(",", ":")),
    args.length_limit,
    n if args.keep_generators else 0,
    args.passes,
    json.dumps(str(out)),
)
(D / (args.label + ".g")).write_text(s)
(D / (args.label + "_meta.json")).write_text(
    json.dumps(
        {
            "input": args.input,
            "input_generators": gens,
            "verified_geometric_source": a.get("verified_geometric_source", False),
        },
        indent=2,
    )
    + "\n"
)
print(D / (args.label + ".g"))
