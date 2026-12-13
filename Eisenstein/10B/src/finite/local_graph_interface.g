# Finite vertex/edge/triangle interface for possible geometric amalgamation.
Read("ten_b/finite/y432_perms.g");;
f123word:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
f1:=Product(f123word,i->pg[i]);;
subidx:=[1,2,3,4,6,7,8,9,10];;h:=Group(pg{subidx});;
# Conjugate f1 along the chain f1--e1--d1--c1--b1--a.
w1:=Concatenation([5],f123word,[4,5,3,4,2,3,1,2]);;
w2:=Concatenation([5],f123word,[4,5,3,4]);;
t1:=Product(w1,i->pg[i]);;t2:=Product(w2,i->pg[i]);;
if f1^t1<>pg[1] or f1^t2<>pg[3] then Error("conjugation convention");fi;
v1:=1^t1;;v2:=1^t2;;
neigh:=Set(Orbit(h,v1));;
if Length(neigh)<>3510 then Error("wrong neighbor orbit");fi;
common:=Intersection(neigh,Set(neigh,x->x^t1));;
edge:=Stabilizer(h,v1);;triangle:=Stabilizer(edge,v2);;
Print("VERTICES=",[1,v1,v2],"\n");
Print("VERTEX_ORDER=",Size(h),"\n");
Print("EDGE_ORDER=",Size(edge),"\n");
Print("TRIANGLE_ORDER=",Size(triangle),"\n");
Print("COMMON_NEIGHBORS=",Length(common),"\n");
Print("EDGE_COMMON_ORBITS=",List(Orbits(edge,common),Length),"\n");
Print("TRIANGLE_INVOLUTION_GROUP_ORDER=",Size(Group(f1,pg[1],pg[3])),"\n");
out:=OutputTextFile("ten_b/finite/local_graph_interface.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"vertices_one_based\":",[1,v1,v2],",\"transport_to_a\":",w1,",\"transport_to_c1\":",w2,
",\"vertex_stabilizer_order\":",Size(h),",\"edge_stabilizer_order\":",Size(edge),",\"triangle_stabilizer_order\":",Size(triangle),
",\"degree\":",Length(neigh),",\"adjacent_common_neighbors\":",Length(common),",\"edge_common_orbit_lengths\":",List(Orbits(edge,common),Length),"}\n");;
CloseStream(out);;
QUIT;
