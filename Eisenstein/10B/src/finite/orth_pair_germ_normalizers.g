# Normalizers of the actual mixed/A3 tangent-image subgroups inside 4.U6.
Read("ten_b/finite/y432_perms.g");;
G:=Group(pg);;
fw:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
t:=Product(fw,i->pg[i]);;a:=pg[1];;
Ht:=Group(pg{[1,2,3,4,6,7,8,9,10]});;
wa:=Concatenation([5],fw,[4,5,3,4,2,3,1,2]);;
wb:=Concatenation([5],fw,[4,5,3,4,2,3]);;
ga:=Product(wa,i->pg[i]);;gb:=Product(wb,i->pg[i]);;
Cpair:=Stabilizer(Ht,1^ga);;
Kmixed:=Stabilizer(Cpair,1^gb);;
Print("MIXED_K=",Size(Kmixed)," PAIR=",Size(Cpair),"\n");
Nmixed:=Normalizer(Cpair,Kmixed);;
if not a in Nmixed or a in Kmixed then Error("mixed swapping normal");fi;
if Nmixed<>Group(Concatenation(GeneratorsOfGroup(Kmixed),[a])) then
  Error("mixed normalizer larger than predicted");
fi;
Print("MIXED_NORMALIZER=",Size(Nmixed)," QUOTIENT=",Size(Nmixed)/Size(Kmixed),"\n");
rw:=[[3],[4],[7],[8],[10],[2,1,6,1,2],[2,1,9,1,2]];;
Kchain:=Group(List(rw,w->Product(w,i->pg[i])));;
Nchain:=Normalizer(Cpair,Kchain);;
if Nchain<>Group(Concatenation(GeneratorsOfGroup(Kchain),[t,a])) then
  Error("chain normalizer larger than predicted");
fi;
Wchain:=Centralizer(G,Kchain);;
middle:=First(Orbit(Wchain,t,OnPoints),r->Order(t*r)=3 and Order(a*r)=3);;
if middle=fail then Error("no A3 middle");fi;
Print("A3_K=",Size(Kchain)," NORMALIZER=",Size(Nchain)," QUOTIENT=",Size(Nchain)/Size(Kchain),"\n");
out:=OutputTextFile("ten_b/finite/orth_pair_germ_normalizers.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"verified\":true,\"pair_order\":",Size(Cpair),
  ",\"mixed\":{\"normal_indices\":[11,1,2],\"isolated_normal_index\":11,",
  "\"image_order\":",Size(Kmixed),",\"component_count\":",Index(Cpair,Kmixed),
  ",\"normalizer_order\":",Size(Nmixed),",\"normalizer_quotient_order\":",Index(Nmixed,Kmixed),
  ",\"normalizer_generated_by_image_and_braiding_normal\":true,",
  "\"two_germ_labels\":[\"b1\",\"a*b1*a\"],\"remaining_symmetric_pair_choice_swaps_germs\":",pg[2]^(t*a)<>pg[2],"},",
  "\"A3\":{\"image_order\":",Size(Kchain),",\"component_count\":",Index(Cpair,Kchain),
  ",\"normalizer_order\":",Size(Nchain),",\"normalizer_quotient_order\":",Index(Nchain,Kchain),
  ",\"normalizer_generated_by_image_and_two_normals\":true,",
  "\"four_normal_center_germ_images_distinct\":",Length(Set([middle,middle^t,middle^a,middle^(t*a)]))=4,"}}\n");;
CloseStream(out);;
QUIT;
