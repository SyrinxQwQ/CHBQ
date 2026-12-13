SetInfoLevel(InfoWarning,0);;
Read("ten_b/finite/y432_perms.g");;
q:=List(pg,x->x*(31672,31673));;
t:=(31672,31673);;
uw:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
u:=Product(uw,i->q[i]);;v:=q[5];;
kgens:=Concatenation(q{[1,2,3,6,7,8,9,10]},[t]);;
if not ForAll(kgens,x->Comm(x,t)=() and Comm(x,u)=() and Comm(x,v)=()) then
  Error("A proposed K generator fails to centralize the mixed normals");
fi;
Kgen:=Group(kgens);; actual:=Size(Kgen);;
if actual<>9170703360 then Error("Wrong generated K order");fi;
out:=OutputTextFile("eleven_b/group/K_generators_check.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"verified\":true,\"calculation_in\":\"faithful C2xFi23 on 31673 points\",\"generators\":[\"a\",\"b1\",\"c1\",\"b2\",\"c2\",\"d2\",\"b3\",\"c3\",\"f2\"],\"centralizes\":[\"f2\",\"f1\",\"e1\"],\"generated_order\":",actual,",\"known_full_centralizer_order\":9170703360,\"equality\":true}\n");;
CloseStream(out);;
Print("PASS: eight ordinary roots plus f2 generate K, order ",actual,"\n");
QUIT_GAP(0);
