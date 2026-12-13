SetInfoLevel(InfoWarning,0);;
f:=FreeGroup(11);; x:=GeneratorsOfGroup(f);;
Read("nine_b/global/preview_seventh_relations.g");;
g:=f/List(integerrels,w->Product(w,j->x[AbsInt(j)]^SignInt(j)));;
p:=PresentationFpGroup(g,0);;TzInitGeneratorImages(p);;
TzOptions(p).printLevel:=1;;TzOptions(p).lengthLimit:=100000;;
TzOptions(p).generatorsLimit:=11;;
TzOptions(p).eliminationsLimit:=1;;
Print("START\n");
for i in [1..80] do
 TzSearch(p);;TzSearchEqual(p);;TzSearch(p);;
 TzEliminateGens(p);;TzPrintStatus(p);;
od;
h:=FpGroupPresentation(p);;pgens:=GeneratorsOfPresentation(p);;hgens:=FreeGeneratorsOfFpGroup(h);;
data:=Concatenation("{\"generators\":",String(Length(hgens)),",\"relators\":",String(List(RelatorsOfFpGroup(h),LetterRepAssocWord)),",\"old_generator_images\":",String(List(TzImagesOldGens(p),w->LetterRepAssocWord(MappedWord(w,pgens,hgens)))),",\"new_generator_preimages\":",String(List(TzPreImagesNewGens(p),LetterRepAssocWord)),"}\n");;
outstream:=OutputTextFile("nine_b/global/preview_seventh_keep.json",false);;SetPrintFormattingStatus(outstream,false);;PrintTo(outstream,data);;CloseStream(outstream);;
Print("DONE\n");QUIT;
