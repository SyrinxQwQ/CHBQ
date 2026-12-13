Read("ten_b/finite/y432_perms.g");;
Read("ten_b/eight_presentation/diagonal_images.g");;

words := [[3],[4],[7],[8],[10],[2,1,6,1,2],[2,1,9,1,2],[6,1,9,1,6]];;
gens := List(words, w -> Product(w, i -> pg[i]));;
C := Group(gens);;
a := pg[1];;
f1 := Product([1,2,3,4,6,7,9], i -> pg[i])^9;;
roots := Orbit(C, gens[1], OnPoints);;
if Length(roots) <> 693 or roots{standard} <> gens then Error("root order"); fi;
if Size(C) <> 36787322880 or Centre(C) <> Group(a,f1) or Size(Centre(C)) <> 4 then
    Error("central subgroup");
fi;

# The triples (g,phi(g),phi^2(g)) and their rotations generate a
# subdirect product. Equality of orders makes each projection an isomorphism.
n := LargestMovedPoint(C);;
shift := PermList(Concatenation([n+1..3*n], [1..n]));;
triples := [[f1,a,f1*a]];;
for i in [1..8] do
    Add(triples,[gens[i], a*roots[firstImages[i]], f1*roots[secondImages[i]]]);
od;
diagonal := List(triples, t -> t[1] * (t[2]^shift) * (t[3]^(shift^2)));;
graph := Group(Concatenation(diagonal, List(diagonal,x -> x^shift), List(diagonal,x -> x^(shift^2))));;
if Size(graph) <> Size(C) then Error("the lift fails the graph test"); fi;
Print("Order-three lift verified on ", Size(graph), " elements. Centre cycle (f1,a,f1*a).\n");
QUIT;
