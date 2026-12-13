# Exact algebraic Y532 enumeration. Spider remains an explicit input.
SetInfoLevel(InfoWarning,0);;
f:=FreeGroup(11);; g:=GeneratorsOfGroup(f);;
edges:=[[1,2],[2,3],[3,4],[4,5],[5,11],[1,6],[6,7],[7,8],[1,9],[9,10]];;
rels:=List(g,x->x^2);;
for i in [1..10] do for j in [i+1..11] do
 if [i,j] in edges then Add(rels,(g[i]*g[j])^3);
 else Add(rels,(g[i]*g[j])^2); fi;
od; od;
spider:=(g[1]*g[2]*g[3]*g[1]*g[6]*g[7]*g[1]*g[9]*g[10])^10;;
Add(rels,spider);;
f123:=(g[1]*g[2]*g[3]*g[4]*g[6]*g[7]*g[9])^9;;
f213:=(g[1]*g[6]*g[7]*g[8]*g[2]*g[3]*g[9])^9;;
subidx:=[1..10];; h:=g{subidx};;
t0:=Runtime();;Print("START Y532 / Y432; relators=",Length(rels),"\n");;
tab:=CosetTableFromGensAndRels(g,rels,h:silent:=true,max:=1000000);;
if tab=fail then Print("INCOMPLETE seconds=",(Runtime()-t0)/1000,"\n");
else
 Print("INDEX=",IndexCosetTab(tab)," seconds=",(Runtime()-t0)/1000,"\n");
 out:=OutputTextFile("ten_b/finite/y532_over_y432_table.json",false);;
 SetPrintFormattingStatus(out,false);;
 PrintTo(out,"{\"table\":",tab,",\"subgroup_indices\":[",JoinStringsWithSeparator(List(subidx,String),","),"]}\n");;
 CloseStream(out);;
fi;
QUIT;
