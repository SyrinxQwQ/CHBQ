# Algebraic Y432 calculation only. The spider relation is an explicit
# INPUT, not claimed to have been proved in the ten-ball geometry.
SetInfoLevel(InfoWarning,0);;
f:=FreeGroup(10);; g:=GeneratorsOfGroup(f);;
edges:=[[1,2],[2,3],[3,4],[4,5],[1,6],[6,7],[7,8],[1,9],[9,10]];;
rels:=List(g,x->x^2);;
for i in [1..9] do for j in [i+1..10] do
 if [i,j] in edges then Add(rels,(g[i]*g[j])^3);
 else Add(rels,(g[i]*g[j])^2); fi;
od; od;
spider:=(g[1]*g[2]*g[3]*g[1]*g[6]*g[7]*g[1]*g[9]*g[10])^10;;
Add(rels,spider);;
f123:=(g[1]*g[2]*g[3]*g[4]*g[6]*g[7]*g[9])^9;;
f213:=(g[1]*g[6]*g[7]*g[8]*g[2]*g[3]*g[9])^9;;
subidx:=[1,2,3,4,6,7,8,9,10];; h:=g{subidx};;
t0:=Runtime();;Print("START Y432 / Y332; relators=",Length(rels),"\n");;
tab:=CosetTableFromGensAndRels(g,rels,h:silent:=true,max:=4000000);;
if tab=fail then Print("INCOMPLETE seconds=",(Runtime()-t0)/1000,"\n");
else
 Print("INDEX=",IndexCosetTab(tab)," seconds=",(Runtime()-t0)/1000,"\n");
 out:=OutputTextFile("ten_b/finite/y432_coset_table.json",false);;
 SetPrintFormattingStatus(out,false);;
 PrintTo(out,"{\"table\":",tab,",\"subgroup_indices\":",subidx,"}\n");;
 CloseStream(out);;
 pg:=List([1..10],i->PermList(tab[2*i-1]));;
 p:=Group(pg);;
 Print("IMAGE_ORDER=",Size(p),"\n");
 Print("IMAGE_ORBITS=",Length(Orbits(p,[1..Length(tab[1])])),"\n");
fi;
QUIT;
