# An independent finite check for the 3510-vertex link of a Fi23 vertex.
# This does not assert that a geometric overlap has this nerve.
Read("ten_b/finite/y432_perms.g");;
G:=Group(pg);;
fw:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
t:=Product(fw,i->pg[i]);;
H:=Group(pg{[1,2,3,4,6,7,8,9,10]});;
wa:=Concatenation([5],fw,[4,5,3,4,2,3,1,2]);;
wb:=Concatenation([5],fw,[4,5,3,4,2,3]);;
wc:=Concatenation([5],fw,[4,5,3,4]);;
ga:=Product(wa,i->pg[i]);;gb:=Product(wb,i->pg[i]);;gc:=Product(wc,i->pg[i]);;
va:=1^ga;;vb:=1^gb;;vc:=1^gc;;
if t^ga<>pg[1] or t^gb<>pg[2] or t^gc<>pg[3] then Error("transport");fi;
V:=Filtered([1..31671],i->i<>1 and i^t=i);;
if Length(V)<>3510 then Error("link degree");fi;
Ko:=Stabilizer(H,va);;
oo:=Orbits(Ko,V);;
Print("LINK_VERTEX_STABILIZER_ORBITS=",SortedList(List(oo,Length)),"\n");
if SortedList(List(oo,Length))<>[1,693,2816] then Error("link rank 3");fi;
J:=Stabilizer(Ko,vb);;
common:=Filtered(V,i->i^pg[1]=i and i^pg[2]=i);;
if Length(common)<>126 then Error("common nonadjacent neighbors");fi;
Sort(common);;
root:=pg[1]^RepresentativeAction(H,va,common[1]);;
orbit:=[common[1]];;invols:=[];;invols[common[1]]:=root;;
for x in orbit do
  for g in GeneratorsOfGroup(J) do
    y:=x^g;
    if not IsBound(invols[y]) then Add(orbit,y);invols[y]:=invols[x]^g;fi;
  od;
od;
if Set(orbit)<>Set(common) then Error("common neighbor transitivity");fi;
adj:=List(common,x->Filtered([1..126],i->common[i]<>x and common[i]^invols[x]=common[i]));;
for i in [1..126] do
  for j in adj[i] do if not i in adj[j] then Error("asymmetry");fi;od;
od;
queue:=[1];;seen:=BlistList([1..126],[1]);;
for i in queue do
  for j in adj[i] do if not seen[j] then seen[j]:=true;Add(queue,j);fi;od;
od;
Print("COMMON_NONSEEDGE_ORDER=",Length(common)," DEGREES=",Set(List(adj,Length))," CONNECTED=",Length(queue),"\n");
edgeStab:=Stabilizer(Ko,vc);;
eo:=Orbits(edgeStab,V);;
far:=Filtered(eo,o->ForAll(o,x->x^pg[1]<>x and x^pg[3]<>x));;
Print("EDGE_ORBIT_LENGTHS=",SortedList(List(eo,Length))," FAR_ORBITS=",List(far,Length),"\n");
tripledata:=[];;
for o in far do
  x:=o[1];;rx:=pg[1]^RepresentativeAction(H,va,x);;
  z:=Filtered(V,i->i^pg[1]=i and i^pg[3]=i and i^rx=i);;
  Add(tripledata,[Length(o),x,z]);;
  Print("FAR_ORBIT=",Length(o)," COMMON_TRIPLE=",Length(z),"\n");
od;
good:=Length(queue)=126 and ForAll(tripledata,d->Length(d[3])>0);;
# The same subgroup is the Fi23 centralizer of the three commuting
# labels t,a,c1.  All their further commuting-label orbits are checked.
fourth:=Filtered(V,i->not i in [va,vc] and i^pg[1]=i and i^pg[3]=i);;
fourorbs:=Orbits(edgeStab,fourth);;fourdata:=[];;
for o in fourorbs do
  x:=o[1];;rx:=pg[1]^RepresentativeAction(H,va,x);;
  W4:=Group(t,pg[1],pg[3],rx);;
  Add(fourdata,[Length(o),x,Size(W4),IsElementaryAbelian(W4)]);;
  Print("FOURTH_NORMAL_ORBIT=",Length(o)," GENERATED_ORDER=",Size(W4),
    " ELEMENTARY_ABELIAN=",IsElementaryAbelian(W4),"\n");
od;
independent4:=ForAll(fourdata,d->d[3]=16 and d[4]);;
out:=OutputTextFile("ten_b/finite/fi22_link_simple_connectivity.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"verified_graph_lemma_hypotheses\":",good,
  ",\"vertices\":3510,\"degree\":693,\"vertex_stabilizer_orbit_lengths\":",SortedList(List(oo,Length)),
  ",\"nonedge_common_vertices\":",common,",\"nonedge_common_adjacency_one_based\":",adj,
  ",\"common_graph_connected_count\":",Length(queue),
  ",\"edge_stabilizer_orbit_lengths\":",SortedList(List(eo,Length)),
  ",\"far_edge_orbit_representatives_and_common_neighbors\":",tripledata,
  ",\"orthogonal_fourth_label_orbits\":",fourdata,
  ",\"all_four_commuting_distinct_labels_independent\":",independent4,"}\n");;
CloseStream(out);;
Print("GRAPH_LEMMA_HYPOTHESES=",good,"\n");
QUIT;
