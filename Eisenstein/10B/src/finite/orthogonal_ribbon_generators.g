# Explicit centralizer elements using only Y332 Artin braid/commutation laws.
# If a^u=j and [j,k]=1, then [a, u k u^-1]=1 before imposing squares.
Read("ten_b/finite/y432_perms.g");;
f123word:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
f1:=Product(f123word,i->pg[i]);;
subidx:=[1,2,3,4,6,7,8,9,10];;
edges:=[[1,2],[2,3],[3,4],[1,6],[6,7],[7,8],[1,9],[9,10]];;
paths:=[[1],[1,2],[1,2,3],[1,2,3,4],fail,[1,6],[1,6,7],[1,6,7,8],[1,9],[1,9,10]];;
uwords:=List([1..10],i->fail);;
for j in subidx do
 path:=paths[j];; u:=[];;
 for m in [2..Length(path)] do Append(u,[path[m],path[m-1]]);od;
 uwords[j]:=u;;
od;
h:=Group(pg{subidx});;
w_a:=Concatenation([5],f123word,[4,5,3,4,2,3,1,2]);;
v_a:=1^Product(w_a,i->pg[i]);;
cc:=Stabilizer(h,v_a);;
candidates:=[];;
for j in subidx do
 uword:=uwords[j];;u:=Product(uword,i->pg[i]);;
 if pg[1]^u<>pg[j] then Error("Artin ribbon transport");fi;
 for k in subidx do
  if j<>k and not SortedList([j,k]) in edges then
   x:=pg[k]^(u^-1);;
   if not x in cc then Error("ribbon centralizer");fi;
   Add(candidates,rec(j:=j,k:=k,u:=uword,x:=x));
  fi;
 od;
od;
allroots:=Group(List(candidates,c->c.x));;
Print("RIBBON_ROOT_CANDIDATES=",Length(candidates),"\n");
Print("ROOT_GENERATED_ORDER=",Size(allroots),"\n");
Print("ROOT_DERIVED_SUBGROUP_ORDER=",Size(DerivedSubgroup(allroots)),"\n");
Print("NORMALS_IN_DERIVED=",f1 in DerivedSubgroup(allroots) and pg[1] in DerivedSubgroup(allroots),"\n");
Print("WITH_NORMALS_ORDER=",Size(Group(Concatenation(GeneratorsOfGroup(allroots),[f1,pg[1]]))),"\n");
selected:=[];;g:=Group(f1,pg[1]);;sizes:=[Size(g)];;
for c in candidates do
 if not c.x in g then
  Add(selected,c);;g:=Group(Concatenation(GeneratorsOfGroup(g),[c.x]));;Add(sizes,Size(g));;
 fi;
od;
Print("SELECTED=",List(selected,c->[c.j,c.k,c.u]),"\n");
Print("INCREMENTAL_ORDERS=",sizes,"\n");
Print("SELECTED_ROOTS_ALONE_ORDER=",Size(Group(List(selected,c->c.x))),"\n");
Print("EXPECTED_FULL_INTERSECTION=",Size(cc),"\n");
out:=OutputTextFile("ten_b/finite/orthogonal_ribbon_generators.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"scope\":\"Artin-ribbon words centralize f1 and a by direct braid and commutation laws; lattice roots checked separately\",\"normal_words\":[",f123word,",[1]],\"all_root_generated_order\":",Size(allroots),",\"with_normals_order\":",Size(g),",\"expected_centralizer_order\":",Size(cc),",\"selected_j_k_transport\":",List(selected,c->[c.j,c.k,c.u]),",\"incremental_orders\":",sizes,"}\n");;
CloseStream(out);;
QUIT;
