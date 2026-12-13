# Recurse inside the eight actual roots perpendicular to f1,a.
# The listed braid edges are A4 band-generator identities in original Y332.
# Omit the parallel pair (6,8) and the unproved based commutation (7,8).
Read("ten_b/finite/y432_perms.g");;
f123word:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
f1:=Product(f123word,i->pg[i]);;
rwords:=[[3],[4],[7],[8],[10],[2,1,6,-1,-2],[2,1,9,-1,-2],[6,1,9,-1,-6]];;
rg:=List(rwords,w->Product(w,i->pg[AbsInt(i)]));;
edges:=[[1,2],[1,6],[1,7],[3,4],[3,6],[3,8],[5,7],[5,8]];;
comm:=function(i,j)local s;s:=SortedList([i,j]);return i<>j and not s in edges and not s in [[6,8],[7,8]];end;;
for e in edges do if Order(rg[e[1]]*rg[e[2]])<>3 then Error("braid image");fi;od;
paths:=[[1]];;uwords:=[[]];;seen:=[1];;head:=1;;
while head<=Length(seen) do
 i:=seen[head];;
 for j in [1..8] do
  if SortedList([i,j]) in edges and not j in seen then
   Add(seen,j);;Add(paths,Concatenation(paths[head],[j]));;Add(uwords,Concatenation(uwords[head],[j,i]));
  fi;
 od;
 head:=head+1;;
od;
if Length(seen)<>8 then Error("ribbon graph disconnected");fi;
candidates:=[];;
for m in [1..8] do
 j:=seen[m];;uword:=uwords[m];;u:=Product(uword,i->rg[i]);;
 if rg[1]^u<>rg[j] then Error("normal transport");fi;
 for k in [1..8] do
  if comm(j,k) then
   x:=rg[k]^(u^-1);;
   if not (x*f1=f1*x and x*pg[1]=pg[1]*x and x*pg[3]=pg[3]*x) then Error("triple centralizer");fi;
   Add(candidates,rec(j:=j,k:=k,u:=uword,x:=x));
  fi;
 od;
od;
g:=Group(List(candidates,c->c.x));;
selected:=[];;small:=Group(());;sizes:=[1];;
for c in candidates do
 if not c.x in small then
  Add(selected,c);;small:=Group(Concatenation(GeneratorsOfGroup(small),[c.x]));;Add(sizes,Size(small));
 fi;
od;
Print("SAFE_RECURSIVE_ROOT_CANDIDATES=",Length(candidates),"\n");
Print("ROOT_GENERATED_ORDER=",Size(g),"\n");
Print("SELECTED=",List(selected,c->[c.j,c.k,c.u]),"\n");
Print("INCREMENTAL_ORDERS=",sizes,"\n");
closed:=[];;cg:=g;;csizes:=[Size(g)];;
for m in [1..8] do
 i:=seen[m];;
 for j in [1..8] do
  if SortedList([i,j]) in edges then
   n:=Position(seen,j);;
   loop:=Concatenation(uwords[m],[j,i],List(Reversed(uwords[n]),v->-v));;
   x:=Product(loop,v->rg[AbsInt(v)]);;
   if not x in cg then Add(closed,loop);;cg:=Group(Concatenation(GeneratorsOfGroup(cg),[x]));;Add(csizes,Size(cg));fi;
  fi;
 od;
od;
Print("SELECTED_CLOSED_RIBBONS=",closed,"\n");
Print("WITH_CLOSED_INCREMENTAL_ORDERS=",csizes,"\n");
Print("EXPECTED_FULL_TRIPLE_CENTRALIZER=53084160\n");
out:=OutputTextFile("ten_b/finite/recursive_ribbon_centralizer.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"scope\":\"Recursive actual-root Artin ribbons, with all used pair relations proven by original A4 or direct commutation identities\",\"root_source_words\":",rwords,",\"braid_edges\":",edges,",\"omitted_pairs\":[[6,8],[7,8]],\"root_candidate_count\":",Length(candidates),",\"root_generated_order\":",Size(g),",\"selected_j_k_transport\":",List(selected,c->[c.j,c.k,c.u]),",\"incremental_orders\":",sizes,",\"selected_closed_ribbons\":",closed,",\"with_closed_incremental_orders\":",csizes,"}\n");;
CloseStream(out);;
QUIT;
