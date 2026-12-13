# Exact local configurations in the certified Fi23 permutation action.
Read("ten_b/finite/y432_perms.g");;
p:=Group(pg);; n:=31671;;
f123word:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
f1:=Product(f123word,i->pg[i]);;
subidx:=[1,2,3,4,6,7,8,9,10];; h:=Group(pg{subidx});;
w_a:=Concatenation([5],f123word,[4,5,3,4,2,3,1,2]);;
w_c1:=Concatenation([5],f123word,[4,5,3,4]);;
w_e1:=Concatenation([5],f123word);;
w_d1:=Concatenation(w_e1,[4,5]);;
words:=[w_a,w_c1,w_e1,w_d1];;
transports:=List(words,w->Product(w,i->pg[i]));;
invols:=[pg[1],pg[3],pg[5],pg[4]];;
if not ForAll([1..4],i->f1^transports[i]=invols[i]) then Error("transport");fi;
vertices:=List(transports,t->1^t);;
comm:=Stabilizer(h,vertices[1]);;
braid:=Stabilizer(h,vertices[3]);;
s3:=Group(f1,pg[5]);;
Print("VERTICES [f1,a,c1,e1,d1]=",Concatenation([1],vertices),"\n");
Print("ORTH_PAIR_CENTRALIZER_ORDER=",Size(comm),"\n");
Print("ORTH_PAIR_CENTER_ORDER=",Size(Centre(comm)),"\n");
Print("ORTH_PAIR_QUOTIENT_BY_NORMALS_ORDER=",Size(comm)/Size(Group(f1,pg[1])),"\n");
Print("BRAID_PAIR_CENTRALIZER_ORDER=",Size(braid),"\n");
Print("BRAID_PAIR_CENTER_ORDER=",Size(Centre(braid)),"\n");
Print("BRAID_PAIR_GENERATED_NORMAL_ORDER=",Size(s3),"\n");
Print("BRAID_S3_NORMALIZER_ORDER=",Size(Normalizer(p,s3)),"\n");
Print("BRAID_PRODUCT_CENTRALIZER_ORDER=",Size(Centralizer(p,f1*pg[5])),"\n");
cases:=[ ["A1^3",[vertices[1],vertices[2]],[f1,pg[1],pg[3]]],
 ["A2+A1",[vertices[3],vertices[1]],[f1,pg[5],pg[1]]],
 ["A3",[vertices[3],vertices[4]],[f1,pg[5],pg[4]]] ];;
for c in cases do
 stab:=Stabilizer(Stabilizer(h,c[2][1]),c[2][2]);;
 Print("TRIPLE ",c[1]," POINTS=",Concatenation([1],c[2])," GENERATED_ORDER=",Size(Group(c[3]))," CENTRALIZER_ORDER=",Size(stab),"\n");
od;
Print("ORTH_PAIR_POINT_ORBITS=",SortedList(List(Orbits(comm,[1..n]),Length)),"\n");
Print("BRAID_PAIR_POINT_ORBITS=",SortedList(List(Orbits(braid,[1..n]),Length)),"\n");
QUIT;
