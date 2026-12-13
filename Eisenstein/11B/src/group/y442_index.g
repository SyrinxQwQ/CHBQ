SetInfoLevel(InfoWarning,0);;
f:=FreeGroup(11);; g:=GeneratorsOfGroup(f);;
# a,b1,c1,d1,e1,b2,c2,d2,e2,b3,c3
edges:=[[1,2],[2,3],[3,4],[4,5],[1,6],[6,7],[7,8],[8,9],[1,10],[10,11]];;
rels:=List(g,x->x^2);;
for i in [1..10] do for j in [i+1..11] do
 if [i,j] in edges then Add(rels,(g[i]*g[j])^3);
 else Add(rels,(g[i]*g[j])^2); fi;
od; od;
Add(rels,(g[1]*g[2]*g[3]*g[1]*g[6]*g[7]*g[1]*g[10]*g[11])^10);;
subidx:=[1,2,3,4,5,6,7,8,10,11];;
t0:=Runtime();;Print("START Y442 / Y432; relators=",Length(rels),"\n");;
tab:=CosetTableFromGensAndRels(g,rels,g{subidx}:silent:=true,max:=16000000);;
if tab=fail then Print("INCOMPLETE seconds=",(Runtime()-t0)/1000,"\n");
else
 Print("INDEX=",IndexCosetTab(tab)," seconds=",(Runtime()-t0)/1000,"\n");
 out:=OutputTextFile("eleven_b/group/y442_over_y432_table.json",false);;
 SetPrintFormattingStatus(out,false);;
 PrintTo(out,"{\"table\":",tab,",\"subgroup_indices\":",subidx,"}\n");;
 CloseStream(out);;
 Print("SAVED\n");
fi;
QUIT;
