Read("ten_b/finite/y432_perms.g");;
f123word:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
f1:=Product(f123word,i->pg[i]);;
idx:=[1,2,3,6,7,8,9,10];;
edges:=[[1,2],[2,3],[1,6],[6,7],[7,8],[1,9],[9,10]];;
paths:=[[1],[1,2],[1,2,3],fail,fail,[1,6],[1,6,7],[1,6,7,8],[1,9],[1,9,10]];;
candidates:=[];;
for j in idx do
 path:=paths[j];;uword:=[];;
 for m in [2..Length(path)] do Append(uword,[path[m],path[m-1]]);od;
 u:=Product(uword,i->pg[i]);;
 for k in idx do
  if j<>k and not SortedList([j,k]) in edges then
   x:=pg[k]^(u^-1);;
   if not(x*f1=f1*x and x*pg[5]=pg[5]*x and x*pg[1]=pg[1]*x) then Error("mixed triple");fi;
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
Print("A2+A1_ROOT_GENERATED_ORDER=",Size(g),"\n");
Print("A2+A1_SELECTED=",List(selected,c->[c.j,c.k,c.u]),"\n");
Print("A2+A1_INCREMENTAL_ORDERS=",sizes,"\n");
idx3:=[1,2,6,7,8,9,10];;
g3:=Group(pg{idx3});;
if not ForAll(pg{idx3},x->x*f1=f1*x and x*pg[5]=pg[5]*x and x*pg[4]=pg[4]*x) then Error("A3 centralizer");fi;
Print("A3_ROOT_INDICES=",idx3,"\n");
Print("A3_ROOT_GENERATED_ORDER=",Size(g3),"\n");
out:=OutputTextFile("ten_b/finite/mixed_triple_root_generators.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"A2_A1_normal_indices\":[11,5,1],\"A2_A1_root_generated_order\":",Size(g),",\"A2_A1_selected_j_k_transport\":",List(selected,c->[c.j,c.k,c.u]),",\"A2_A1_incremental_orders\":",sizes,",\"A3_normal_indices\":[11,5,4],\"A3_root_indices\":",idx3,",\"A3_root_generated_order\":",Size(g3),"}\n");;
CloseStream(out);;
QUIT;
