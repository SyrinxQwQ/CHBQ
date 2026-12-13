Read("ten_b/finite/y432_perms.g");;
Reset(GlobalMersenneTwister,20261209);;
RandWord:=function(n) return List([1..n],i->Random([1..10])); end;;
Ev:=w->Product(w,i->pg[i]);;
RepWord:=function(w,n) return Concatenation(List([1..n],i->w));end;;
tries:=0;;found:=false;;t0:=Runtime();;
repeat
 xw:=RandWord(40);; x:=Ev(xw);; ox:=Order(x);;
until ox in [20,28,60];;
xw:=RepWord(xw,ox/2);;x:=x^(ox/2);;
Print("X_FROM_ORDER=",ox,"\n");;
for ytrial in [1..100] do
 repeat yw:=RandWord(40);;y:=Ev(yw);;oy:=Order(y);;until oy=9;
 yw:=RepWord(yw,3);;y:=y^3;;
 for k in [1..500] do
  hw:=RandWord(30);;hh:=Ev(hw);;yy:=y^hh;; tries:=tries+1;;
  if Order(x*yy)=28 and Order(x^(yy*yy)*(x*yy)^14)=5 then
   yyw:=Concatenation(Reversed(hw),yw,hw);;
   found:=true;;break;
  fi;
 od;
 if found then break;fi;
od;
if not found then Print("FAILED_STANDARD_PAIR\n");QUIT_GAP(1);fi;
Print("FOUND tries=",tries," seconds=",(Runtime()-t0)/1000,"\n");;
Print("CHECK_ORDERS=",[Order(x),Order(yy),Order(x*yy),Order(x^(yy*yy)*(x*yy)^14)],"\n");;
out:=OutputTextFile("ten_b/finite/standard_pair.json",false);;
SetPrintFormattingStatus(out,false);;
PrintTo(out,"{\"a_word\":",xw,",\"b_word\":",yyw,",\"a\":",List([1..31671],i->i^x),",\"b\":",List([1..31671],i->i^yy),"}\n");;
CloseStream(out);;
QUIT;
