Read("ten_b/finite/y432_perms.g");;
f123word:=Concatenation(List([1..9],i->[1,2,3,4,6,7,9]));;
f1:=Product(f123word,i->pg[i]);;
idx:=[1,2,3,6,7,8,9,10];;
g:=Group(pg{idx});;
Print("ROOT_INDICES=",idx,"\n");
Print("ALL_COMMUTE_WITH_F1_E1=",ForAll(pg{idx},x->x*f1=f1*x and x*pg[5]=pg[5]*x),"\n");
Print("ROOT_GENERATED_ORDER=",Size(g),"\n");
Print("ROOT_GENERATED_CENTER_ORDER=",Size(Centre(g)),"\n");
Print("ROOT_GENERATED_PERFECT=",IsPerfectGroup(g),"\n");
# The ordinary diagram root d1 braids with e1; adding it leaves f1 fixed.
Print("ADD_D1_GENERATED_ORDER=",Size(Group(pg{Concatenation(idx,[4])})),"\n");
QUIT;
