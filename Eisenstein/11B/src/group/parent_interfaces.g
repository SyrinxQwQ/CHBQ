SetInfoLevel(InfoWarning,0);;
Read("ten_b/finite/y432_perms.g");;
P:=Group(pg);; q:=List(pg,x->x*(31672,31673));; H:=Group(q);;
ev:=function(a,w)return Product(w,i->a[i]);end;;
u0:=ev(pg,Concatenation(List([1..9],i->[1,2,3,4,6,7,9])));;
t:=(31672,31673);;u:=u0*t;;v:=q[5];;a:=q[1];;b:=q[2];;c:=q[3];;
C0:=Group(pg{[1,2,3,4,6,7,8,9,10]});;
C:=ClosureGroup(C0,t);;
Print("H_ORDER=",Size(H)," C_ORDER=",Size(C),"\n");
if not u in C or not t in C then Error("pair membership");fi;
K0:=Centralizer(C0,pg[5]);;K:=ClosureGroup(K0,t);;
Print("MIXED_K_ORDER=",Size(K)," INDEX=",Index(C,K),"\n");
normK:=Normalizer(C,K);;
Print("MIXED_N_ORDER=",Size(normK)," EXPECTED=",normK=ClosureGroup(K,u)," INDEX=",Index(normK,K),"\n");
cases:=[
 ["A1^2",[t,u]],
 ["A1^3",[t,u,a]],
 ["A1+A2",[t,u,v]],
 ["A1^4",[t,u,a,c]],
 ["2A1+A2",[t,u,v,a]],
 ["A1+A3",[t,u,v,q[4]]],
 ["A6_braid_bridge_image",[t,q[1],q[6]]],
 ["A6_chain_bridge_image",[t,q[1],q[6],q[7]]]
];;
out:=OutputTextFile("eleven_b/group/parent_interfaces.json",false);;
SetPrintFormattingStatus(out,false);;PrintTo(out,"{\"group\":\"3.Fi24\",\"calculation_in\":\"C2xFi23\",\"normalizer\":{\"C_order\":",Size(C),",\"K_order\":",Size(K),",\"index\":",Index(C,K),",\"normalizer_order\":",Size(normK),",\"normalizer_equals_Ku\":",normK=ClosureGroup(K,u),"},\"cases\":[");;
for ci in [1..Length(cases)] do
 cas:=cases[ci];;W:=Group(cas[2]);;L:=H;;
 for x in cas[2] do L:=Centralizer(L,x);od;
 D:=Centralizer(H,L);;
 Print(cas[1]," W=",Size(W)," K=",Size(L)," D=",Size(D)," D_equals_W=",D=W,"\n");
 if ci>1 then PrintTo(out,",");fi;
 PrintTo(out,"{\"normal_type\":\"",cas[1],"\",\"normal_order\":",Size(W),",\"centralizer_order\":",Size(L),",\"double_centralizer_order\":",Size(D),",\"double_centralizer_equals_normals\":",D=W,"}");
od;
PrintTo(out,"]}\n");;CloseStream(out);;
QUIT;
