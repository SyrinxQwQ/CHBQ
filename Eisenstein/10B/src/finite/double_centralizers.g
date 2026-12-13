# Double centralizers of actual normal configurations, in the certified Fi23
# action.  No abstract group classification is used for the equalities.
Read("ten_b/finite/y432_perms.g");;
G:=Group(pg);;
fw:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
t:=Product(fw,i->pg[i]);;
a:=pg[1];; c1:=pg[3];; e1:=pg[5];; d1:=pg[4];;
Ht:=Group(pg{[1,2,3,4,6,7,8,9,10]});;
wa:=Concatenation([5],fw,[4,5,3,4,2,3,1,2]);;
wc1:=Concatenation([5],fw,[4,5,3,4]);;
we1:=Concatenation([5],fw);;
wd1:=Concatenation(we1,[4,5]);;
paths:=List([wa,wc1,we1,wd1],w->Product(w,i->pg[i]));;
verts:=List(paths,w->1^w);;
if not ForAll([1..4],i->t^paths[i]=[a,c1,e1,d1][i]) then
  Error("normal transport convention");
fi;
cases:=[
  ["A1",[t],[]],
  ["A1^2",[t,a],[verts[1]]],
  ["A2",[t,e1],[verts[3]]],
  ["A1^3",[t,a,c1],[verts[1],verts[2]]],
  ["A2+A1",[t,e1,a],[verts[3],verts[1]]],
  ["A3",[t,e1,d1],[verts[3],verts[4]]]
];;
out:=OutputTextFile("ten_b/finite/double_centralizers.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"group\":\"Fi23\",\"degree\":31671,\"cases\":[");;
for ci in [1..Length(cases)] do
  cas:=cases[ci];; W:=Group(cas[2]);; K:=Ht;;
  for v in cas[3] do K:=Stabilizer(K,v);; od;
  if not ForAll(GeneratorsOfGroup(K),k->ForAll(cas[2],n->k*n=n*k)) then
    Error("point stabilizer is not normal centralizer");
  fi;
  Print("BEGIN ",cas[1]," K_ORDER=",Size(K)," W_ORDER=",Size(W),"\n");
  D:=Centralizer(G,K);;
  equality:=D=W;;
  DZ:=Centre(D);; WZ:=Centre(W);;
  if ci>1 then PrintTo(out,","); fi;
  PrintTo(out,"{\"normal_type\":\"",cas[1],"\",\"normal_group_order\":",Size(W),
    ",\"tangent_image_order\":",Size(K),",\"double_centralizer_order\":",Size(D),
    ",\"double_centralizer_equals_normal_group\":",equality,
    ",\"normal_group_structure\":\"",StructureDescription(W),"\"",
    ",\"double_centralizer_structure\":\"",StructureDescription(D),"\"",
    ",\"ordered_normal_ambiguity_order\":",Size(Centralizer(D,W)),
    ",\"normal_center_order\":",Size(WZ),
    ",\"normal_center_structure\":\"",StructureDescription(WZ),"\"",
    ",\"tangent_center_order\":",Size(Centre(K)),
    ",\"tangent_derived_order\":",Size(DerivedSubgroup(K)),"}");
  Print("RESULT ",cas[1]," DOUBLE_ORDER=",Size(D)," EQUAL_NORMAL=",equality,
    " DOUBLE_STRUCTURE=",StructureDescription(D)," ORDERED_AMBIGUITY=",Size(Centralizer(D,W)),"\n");
od;
PrintTo(out,"]}\n");; CloseStream(out);;
QUIT;
