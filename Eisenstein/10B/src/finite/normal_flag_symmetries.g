# Exact setwise normal-flag stabilizers through explicit tuple transports.
# Their quotient images exhaust the graph automorphisms, so no assumption
# about an abstract normalizer classification enters the certificate.
Read("ten_b/finite/y432_perms.g");;
G:=Group(pg);;
fw:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
rr:=ShallowCopy(pg);;rr[11]:=Product(fw,i->pg[i]);;
Ht:=Group(pg{[1,2,3,4,6,7,8,9,10]});;
rootpaths:=[
 [11,5,4,3,2,1], [11,5,4,3,2], [11,5,4,3], [11,5,4], [11,5],
 [11,5,4,3,2,1,6], [11,5,4,3,2,1,6,7], [11,5,4,3,2,1,6,7,8],
 [11,5,4,3,2,1,9], [11,5,4,3,2,1,9,10], [11]
];;
trans:=[];;labels:=[];;
for i in [1..11] do
  path:=rootpaths[i];;g:=();;
  for j in [2..Length(path)] do g:=g*rr[path[j]]*rr[path[j-1]];od;
  if rr[11]^g<>rr[i] then Error("root path");fi;
  trans[i]:=g;;labels[i]:=1^g;;
od;
TupleTransport:=function(indices,pi)
  local source,target,gg,ss,k,hh;
  source:=labels{indices};target:=List([1..Length(indices)],i->source[i^pi]);
  gg:=trans[indices[1^pi]];ss:=Ht^gg;
  for k in [2..Length(indices)] do
    hh:=RepresentativeAction(ss,source[k]^gg,target[k]);
    if hh=fail then return fail;fi;
    gg:=gg*hh;ss:=Stabilizer(ss,target[k]);
  od;
  if List(source,x->x^gg)<>target then Error("tuple map");fi;
  return gg;
end;;
cases:=[
 ["A1^2",[11,1],[(1,2)],4,2],
  ["A2",[11,5],[(1,2)],6,2],
 ["A1^3",[11,1,3],[(1,2),(2,3)],8,6],
 ["A1^4",[11,1,3,7],[(1,2),(2,3),(3,4)],16,24],
 ["A2+A1",[11,5,1],[(1,2)],12,2],
  ["A3",[11,5,4],[(1,3)],24,2],
 ["A2+2A1",[11,5,1,3],[(1,2),(3,4)],24,4],
 ["2A2",[11,5,3,2],[(1,2),(3,4),(1,3)(2,4)],36,8],
 ["A3+A1",[11,5,4,1],[(1,3)],48,2],
 ["A4",[11,5,4,3],[(1,4)(2,3)],120,2]
];;
out:=OutputTextFile("ten_b/finite/normal_flag_symmetries.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"verified\":true,\"scope\":\"Finite normal-flag stabilizers only\",\"cases\":[");;
for ci in [1..Length(cases)] do
  ca:=cases[ci];;indices:=ca[2];;pts:=labels{indices};;W:=Group(rr{indices});;
  if Size(W)<>ca[4] then Error("normal-group order");fi;
  kk:=Ht;;for j in [2..Length(indices)] do kk:=Stabilizer(kk,pts[j]);od;
  tg:=List(ca[3],pi->TupleTransport(indices,pi));;
  if fail in tg then Error("graph symmetry not realized");fi;
  nn:=Group(Concatenation(GeneratorsOfGroup(kk),tg));;
  act:=ActionHomomorphism(nn,pts);;im:=Image(act);;
  if Size(im)<>ca[5] or Size(Kernel(act))<>Size(kk) then Error("setwise stabilizer quotient");fi;
  for g in tg do
    if not ForAll(rr{indices},r->r^g in rr{indices}) then Error("root-action mismatch");fi;
  od;
  Print("TYPE=",ca[1]," W=",Size(W)," POINTWISE=",Size(kk),
    " SETWISE=",Size(nn)," IMAGE=",Size(im)," STRUCTURE=",StructureDescription(im),"\n");
  if ci>1 then PrintTo(out,",");fi;
  PrintTo(out,"{\"normal_type\":\"",ca[1],"\",\"source_root_indices\":",indices,
    ",\"conjugacy_class_point_labels\":",pts,",\"normal_group_order\":",Size(W),
    ",\"normal_center_order\":",Size(Centre(W)),
    ",\"pointwise_stabilizer_order\":",Size(kk),
    ",\"setwise_stabilizer_order\":",Size(nn),
    ",\"setwise_image_order\":",Size(im),
    ",\"setwise_image_structure\":\"",StructureDescription(im),"\"",
    ",\"realized_tuple_permutations_one_based\":",List(ca[3],pi->List([1..Length(indices)],i->i^pi)),
    ",\"all_required_symmetries_realized\":true}");
od;
PrintTo(out,"]}\n");;CloseStream(out);;
QUIT;
