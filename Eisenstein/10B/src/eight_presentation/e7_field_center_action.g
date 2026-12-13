Read("ten_b/finite/y432_perms.g");;
rw:=[[3],[4],[7],[8],[10],[2,1,6,1,2],[2,1,9,1,2],[6,1,9,1,6]];;
rg:=List(rw,w->Product(w,i->pg[i]));;
f1:=Product(Concatenation(List([1..9],i->[1,2,3,4,6,7,9])),i->pg[i]);;
a:=pg[1];;G:=Group(pg);;H:=Group(rg{[1..7]});;C:=Group(rg);;
Print("H7_ORDER=",Size(H)," C4U6_ORDER=",Size(C),"\n");
e7cent:=Centralizer(G,H);;Print("POINTWISE_CENTRALIZER_IN_FI23=",Size(e7cent),"\n");
pairnormalizer:=Stabilizer(e7cent,Set([f1,a]),OnSets);;
pointnormalizer:=Intersection(Centralizer(e7cent,f1),Centralizer(e7cent,a));;
Print("PAIR_NORMALIZER_ORDER=",Size(pairnormalizer)," ORDERED_PAIR_CENTRALIZER_ORDER=",Size(pointnormalizer),"\n");
g:=RepresentativeAction(pairnormalizer,f1,a,OnPoints);;
if g=fail then Error("no interchange in the Fi23 centralizer");fi;
if not ForAll(rg{[1..7]},r->r^g=r) then Error("not fixed");fi;
Print("NORMAL_IMAGES=",[f1^g=a,a^g=f1,(f1*a)^g=f1*a],"\n");
roots:=Orbit(C,rg[1],OnPoints);;
image:=Position(roots,rg[8]^g);;Print("EIGHTH_IMAGE=",image," ORIGINAL=",Position(roots,rg[8]),"\n");
std:=List(rg,r->Position(roots,r));;
perms:=List(rg,r->Permutation(r,roots,OnPoints));;
seen:=[];;words:=[];;queue:=[];;
for i in [1..8] do
 if not IsBound(seen[std[i]]) then seen[std[i]]:=true;;words[std[i]]:=[i];;Add(queue,std[i]);fi;
od;
k:=1;;
while not IsBound(words[image]) do
 r:=queue[k];;k:=k+1;;
 for i in [1..8] do
  ss:=r^perms[i];;
  if not IsBound(seen[ss]) then seen[ss]:=true;;words[ss]:=Concatenation([i],words[r],[i]);;Add(queue,ss);fi;
 od;
od;
if Product(words[image],i->rg[i])<>rg[8]^g then Error("word witness");fi;
out:=OutputTextFile("ten_b/eight_presentation/e7_field_center_action.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"verified\":true,\"H7_order\":",Size(H),",\"centralizer_in_Fi23_order\":",Size(e7cent),",\"pair_normalizer_order\":",Size(pairnormalizer),",\"ordered_pair_centralizer_order\":",Size(pointnormalizer),",\"normal_center_action\":\"swaps f1 and a, fixes f1*a\",\"standard8_indices\":",std,",\"eighth_image_index\":",image,",\"eighth_image_word_in_standard8\":",words[image],",\"field_lift_permutation\":",List([1..31671],i->i^g),"}\n");;
CloseStream(out);;
QUIT;
