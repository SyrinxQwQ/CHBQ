# Optional independent GAP check for the local cubic B3 quotient.
# All generators here are positive local orbifold meridians.
SetInfoLevel(InfoFpGroup, 0);
f := FreeGroup("a", "b");;
a := f.1;;
b := f.2;;
g := f / [a^3, b^3, a*b*a/(b*a*b)];;
p := Image(IsomorphismPermGroup(g));;
Assert(0, Size(p)=24);
Assert(0, Size(Center(p))=2);
Print("Local cubic B3 quotient order: ",Size(p),"\n");
Print("Structure: ",StructureDescription(p),"\n");
Print("Center order: ",Size(Center(p)),"\n");
Print("Abelian invariants: ",AbelianInvariants(g),"\n");
QUIT;
