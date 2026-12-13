Read("nine_b/global/fischer_action.g");;
G := Group(List(ambientPerms, PermList));;
C := Group(List(centralizerPerms, PermList));;
if Size(G) <> 64561751654400 or Size(C) <> 18393661440 or Index(G,C) <> 3510 then
    Error("unexpected Fischer action");
fi;
Print("Group ",Size(G)," centralizer ",Size(C)," index ",Index(G,C),"\n");
QUIT;
