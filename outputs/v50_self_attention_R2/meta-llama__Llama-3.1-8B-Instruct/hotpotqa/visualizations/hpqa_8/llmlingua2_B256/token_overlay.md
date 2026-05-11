# hpqa_8 | llmlingua2 | B=256

## Verification
- **Question:** Who is older, Annie Morton or Terry Richardson?
- **Gold answer(s):** 'Terry Richardson'
- **Prediction:** 'Terry Richardson.'
- **EM / F1:** 100% / 100%
- **Model / dataset:** meta-llama/Llama-3.1-8B-Instruct / hotpotqa

_method=`llmlingua2`, budget B=256, dropped_chunks=0, retained_chunks=5_  

## Compressed context (kept words plain, dropped words `~~struck~~`)

### [DOC 1 | id=doc_gold_0]
~~born~~ ~~October~~ ~~8,~~ ~~1970)~~ ~~is~~ ~~an~~ ~~American~~ ~~model~~ ~~born~~ ~~in~~ ~~Pennsylvania.~~ ~~She~~ ~~has~~ ~~appeared~~ ~~on~~ ~~the~~ ~~covers~~ ~~of~~ ~~"British~~ ~~Vogue",~~ ~~"ID",~~ ~~"Marie~~ ~~Claire",~~ ~~and~~ ~~other~~ ~~magazines.~~ ~~She~~ ~~has~~ ~~been~~ ~~photographed~~ ~~by~~ ~~Helmut~~ ~~Newton;~~ ~~Peter~~ ~~Lindbergh;~~ ~~Annie~~ ~~Leibovitz;~~ ~~Richard~~ ~~Avedon;~~ ~~Juergen~~ ~~Teller;~~ ~~Paul~~ ~~Jasmin,~~ ~~Mary~~ ~~Ellen~~ ~~Mark~~ ~~and~~ ~~Terry~~ ~~Richardson,~~ ~~and~~ ~~modeled~~ ~~for~~ ~~Donna~~ ~~Karan,~~ ~~Givenchy,~~ ~~Guerlain,~~ ~~Chanel,~~ ~~"Harper's~~ ~~Bazaar",~~ ~~"Sports~~ ~~Illustrated"~~ ~~and~~ ~~Victoria's~~ ~~Secret.~~ ~~A~~ ~~long~~ ~~time~~ ~~vegetarian,~~ ~~an~~ ~~advocate~~ ~~for~~ ~~organic~~ ~~lifestyle~~ ~~choices~~ ~~and~~ ~~natural~~ ~~healthcare.~~ ~~She~~ ~~co-founded~~ ~~Tsi-La~~ ~~Organics,~~ ~~a~~ ~~"Green~~ ~~Luxury"~~ ~~company~~ ~~that~~ ~~creates~~ ~~and~~ ~~sells~~ ~~vegan,~~ ~~organic~~ ~~perfume~~ ~~and~~ ~~skin~~ ~~care~~ ~~products.~~

### [DOC 2 | id=doc_gold_1]
~~le~~ ~~Terry"~~ ~~Richardson~~ ~~(born~~ ~~August~~ ~~14,~~ ~~1965)~~ ~~is~~ ~~an~~ ~~American~~ ~~fashion~~ ~~and~~ ~~portrait~~ ~~photographer~~ ~~who~~ ~~has~~ ~~shot~~ ~~advertising~~ ~~campaigns~~ ~~for~~ ~~Marc~~ ~~Jacobs,~~ ~~Aldo,~~ ~~Supreme,~~ ~~Sisley,~~ ~~Tom~~ ~~Ford,~~ ~~and~~ ~~Yves~~ ~~Saint~~ ~~Laurent~~ ~~among~~ ~~others.~~ ~~He~~ ~~has~~ ~~also~~ ~~done~~ ~~work~~ ~~for~~ ~~magazines~~ ~~such~~ ~~as~~ ~~"Rolling~~ ~~Stone",~~ ~~"GQ",~~ ~~"Vogue",~~ ~~"Vanity~~ ~~Fair",~~ ~~"Harper's~~ ~~Bazaar",~~ ~~"i-D",~~ ~~and~~ ~~"Vice".~~

### [DOC 3 | id=doc_2]
~~–10~~ ~~VCU~~ ~~Rams~~ ~~men's~~ ~~basketball~~ ~~team~~ ~~represented~~ ~~Virginia~~ ~~Commonwealth~~ ~~University~~ ~~during~~ ~~the~~ ~~2009–10~~ ~~college~~ ~~basketball~~ ~~season.~~ ~~This~~ ~~was~~ ~~head~~ ~~coach~~ ~~Shaka~~ ~~Smart's~~ ~~first~~ ~~season~~ ~~at~~ ~~VCU.~~ ~~The~~ ~~Rams~~ ~~compete~~ ~~in~~ ~~the~~ ~~Colonial~~ ~~Athletic~~ ~~Association~~ ~~and~~ ~~played~~ ~~their~~ ~~home~~ ~~games~~ ~~at~~ ~~Stuart~~ ~~C.~~ ~~Siegel~~ ~~Center.~~ ~~They~~ ~~finished~~ ~~the~~ ~~season~~ ~~27–9,~~ ~~11–7~~ ~~in~~ ~~CAA~~ ~~play~~ ~~and~~ ~~lost~~ ~~in~~ ~~the~~ ~~semifinals~~ ~~of~~ ~~the~~ ~~2010~~ ~~CAA~~ ~~Men's~~ ~~Basketball~~ ~~Tournament.~~ ~~They~~ ~~were~~ ~~champions~~ ~~of~~ ~~the~~ ~~2010~~ ~~College~~ ~~Basketball~~ ~~Invitational.~~

### [DOC 4 | id=doc_3]
~~oul~~ ~~Victor~~ ~~Lufbery~~ ~~(March~~ ~~14,~~ ~~1885~~ ~~–~~ ~~May~~ ~~19,~~ ~~1918)~~ ~~was~~ ~~a~~ ~~French~~ ~~and~~ ~~American~~ ~~fighter~~ ~~pilot~~ ~~and~~ ~~flying~~ ~~ace~~ ~~in~~ ~~World~~ ~~War~~ ~~I.~~ ~~Because~~ ~~he~~ ~~served~~ ~~in~~ ~~both~~ ~~the~~ ~~French~~ ~~Air~~ ~~Force,~~ ~~and~~ ~~later~~ ~~the~~ ~~United~~ ~~States~~ ~~Army~~ ~~Air~~ ~~Service~~ ~~in~~ ~~World~~ ~~War~~ ~~I,~~ ~~he~~ ~~is~~ ~~sometimes~~ ~~listed~~ ~~alternately~~ ~~as~~ ~~a~~ ~~French~~ ~~ace~~ ~~or~~ ~~as~~ ~~an~~ ~~American~~ ~~ace.~~ ~~Officially,~~ ~~all~~ ~~but~~ ~~one~~ ~~of~~ ~~his~~ ~~17~~ ~~combat~~ ~~victories~~ ~~came~~ ~~while~~ ~~flying~~ ~~in~~ ~~French~~ ~~units.~~

### [DOC 5 | id=doc_4]
~~Ford~~ ~~Freeway~~ ~~refers~~ ~~to~~ ~~Interstate~~ ~~Highways~~ ~~named~~ ~~for~~ ~~former~~ ~~President~~ ~~Gerald~~ ~~R.~~ ~~Ford~~ ~~in~~ ~~Omaha~~ ~~(where~~ ~~he~~ ~~was~~ ~~born)~~ ~~and~~ ~~Michigan~~ ~~(where~~ ~~he~~ ~~grew~~ ~~up~~ ~~and~~ ~~was~~ ~~a~~ ~~Congressman):~~
