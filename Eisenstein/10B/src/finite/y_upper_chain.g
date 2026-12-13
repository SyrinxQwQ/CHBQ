# No classification of Y groups is used for these finite upper bounds.
# Base E6 is enumerated over the trivial subgroup. Each larger group
# contains a quotient of the preceding presented group.
SetInfoLevel(InfoWarning,0);;
MakeY:=function(arms,spiderOn)
 local n,f,g,edges,roots,cursor,k,j,i,rels,spider;
 n:=1+Sum(arms); f:=FreeGroup(n); g:=GeneratorsOfGroup(f);
 edges:=[];roots:=[];cursor:=2;
 for k in [1..3] do
  Add(roots,[cursor..cursor+arms[k]-1]);
  Add(edges,[1,cursor]);
  for j in [cursor..cursor+arms[k]-2] do Add(edges,[j,j+1]); od;
  cursor:=cursor+arms[k];
 od;
 rels:=List(g,x->x^2);
 for i in [1..n-1] do for j in [i+1..n] do
  if [i,j] in edges then Add(rels,(g[i]*g[j])^3);
  else Add(rels,(g[i]*g[j])^2); fi;
 od; od;
 if spiderOn then
  spider:=Product([1..3],k->g[1]*g[roots[k][1]]*g[roots[k][2]])^10;
  Add(rels,spider);
 fi;
 return rec(g:=g,rels:=rels,roots:=roots);
end;;
specs:=[rec(name:="E6",arms:=[1,2,2],spider:=false,omit:="all"),
 rec(name:="Y222",arms:=[2,2,2],spider:=true,omit:=3),
 rec(name:="Y322",arms:=[3,2,2],spider:=true,omit:=4),
 rec(name:="Y332",arms:=[3,3,2],spider:=true,omit:=7)];;
bound:=1;;
for spec in specs do
 y:=MakeY(spec.arms,spec.spider);;
 if spec.omit="all" then subidx:=[];;
 else subidx:=Filtered([1..Length(y.g)],i->i<>spec.omit);; fi;
 t0:=Runtime();;Print("START ",spec.name,"\n");;
 tab:=CosetTableFromGensAndRels(y.g,y.rels,y.g{subidx}:silent:=true,max:=4000000);;
 if tab=fail then Print("INCOMPLETE ",spec.name,"\n");;QUIT_GAP(1);fi;
 idx:=IndexCosetTab(tab);;bound:=bound*idx;;
 Print(spec.name," INDEX=",idx," BOUND=",bound," SECONDS=",(Runtime()-t0)/1000,"\n");;
 out:=OutputTextFile(Concatenation("ten_b/finite/",spec.name,"_chain_table.json"),false);;
 SetPrintFormattingStatus(out,false);;
 PrintTo(out,"{\"table\":",tab,",\"subgroup_indices\":",subidx,",\"arms\":",spec.arms,"}\n");;
 CloseStream(out);;
od;
Print("Y532_BOUND=",bound*31671,"\n");;
QUIT;
