# Artin ribbons for an ordered pair of orthogonal Y332 nodes; f1 stays fixed.
Read("ten_b/finite/y432_perms.g");;
f123word:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
f1:=Product(f123word,i->pg[i]);;
idx:=[1,2,3,4,6,7,8,9,10];;
edges:=[[1,2],[2,3],[3,4],[1,6],[6,7],[7,8],[1,9],[9,10]];;
adj:=function(i,j)return SortedList([i,j]) in edges;end;;
configs:=[[1,3]];;words:=[[]];;head:=1;;
while head<=Length(configs) do
 config:=configs[head];;u:=words[head];;
 for which in [1,2] do
  i:=config[which];;other:=config[3-which];;
  for j in idx do
   if adj(i,j) and j<>other and not adj(j,other) then
    next:=ShallowCopy(config);;next[which]:=j;;
    if not next in configs then
     Add(configs,next);;Add(words,Concatenation(u,[j,i]));
    fi;
   fi;
  od;
 od;
 head:=head+1;;
od;
Print("REACHABLE_ORDERED_ORTHOGONAL_CONFIGURATIONS=",Length(configs),"\n");
candidates:=[];;
for m in [1..Length(configs)] do
 config:=configs[m];;uword:=words[m];;u:=Product(uword,i->pg[i]);;
 if pg[1]^u<>pg[config[1]] or pg[3]^u<>pg[config[2]] then Error("pair ribbon");fi;
 for k in idx do
  if not k in config and ForAll(config,j->not adj(j,k)) then
   x:=pg[k]^(u^-1);;
   if not(x*f1=f1*x and x*pg[1]=pg[1]*x and x*pg[3]=pg[3]*x) then Error("triple centralizer");fi;
   Add(candidates,rec(config:=config,k:=k,u:=uword,x:=x));
  fi;
 od;
od;
g:=Group(List(candidates,c->c.x));;
Print("ROOT_CANDIDATES=",Length(candidates),"\n");
Print("ROOT_GENERATED_ORDER=",Size(g),"\n");
selected:=[];;small:=Group(());;sizes:=[1];;
for c in candidates do
 if not c.x in small then
  Add(selected,c);;small:=Group(Concatenation(GeneratorsOfGroup(small),[c.x]));;Add(sizes,Size(small));
 fi;
od;
Print("SELECTED=",List(selected,c->[c.config,c.k,c.u]),"\n");
Print("INCREMENTAL_ORDERS=",sizes,"\n");
Print("CENTER_ORDER=",Size(Centre(g)),"\n");
closed:=[];;withclosed:=g;;closedsizes:=[Size(g)];;
for m in [1..Length(configs)] do
 config:=configs[m];;u:=words[m];;
 for which in [1,2] do
  i:=config[which];;other:=config[3-which];;
  for j in idx do
   if adj(i,j) and j<>other and not adj(j,other) then
    next:=ShallowCopy(config);;next[which]:=j;;
    n:=Position(configs,next);;
    loop:=Concatenation(u,[j,i],List(Reversed(words[n]),v->-v));;
    x:=Product(loop,v->pg[AbsInt(v)]);;
    if x*f1<>f1*x or x*pg[1]<>pg[1]*x or x*pg[3]<>pg[3]*x then Error("closed ribbon");fi;
    if not x in withclosed then
     Add(closed,loop);;withclosed:=Group(Concatenation(GeneratorsOfGroup(withclosed),[x]));;
     Add(closedsizes,Size(withclosed));
    fi;
   fi;
  od;
 od;
od;
Print("SELECTED_CLOSED_RIBBONS=",closed,"\n");
Print("WITH_CLOSED_INCREMENTAL_ORDERS=",closedsizes,"\n");

out:=OutputTextFile("ten_b/finite/orthogonal_triple_ribbon_generators.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"scope\":\"Artin ribbon words centralizing three explicit primitive orthogonal normal roots f1,a,c1\",\"normal_indices\":[11,1,3],\"reachable_ordered_configurations\":",Length(configs),",\"root_candidates\":",Length(candidates),",\"root_generated_order\":",Size(g),",\"center_order\":",Size(Centre(g)),",\"selected_config_k_transport\":",List(selected,c->[c.config,c.k,c.u]),",\"incremental_orders\":",sizes,",\"selected_closed_ribbons\":",closed,",\"with_closed_incremental_orders\":",closedsizes,"}\n");;
CloseStream(out);;
QUIT;
