# hpqa_3 | llmlingua2 | B=512

## Verification
- **Question:** Are the Laleli Mosque and Esma Sultan Mansion located in the same neighborhood?
- **Gold answer(s):** 'no'
- **Prediction:** 'Laleli, Fatih.'
- **EM / F1:** 0% / 0%
- **Model / dataset:** meta-llama/Llama-3.1-8B-Instruct / hotpotqa

_method=`llmlingua2`, budget B=512, dropped_chunks=0, retained_chunks=5_  

## Compressed context (kept words plain, dropped words `~~struck~~`)

### [DOC 1 | id=doc_gold_0]
~~Mosque~~ ~~(Turkish:~~ ~~"Laleli~~ ~~Camii,~~ ~~or~~ ~~Tulip~~ ~~Mosque"~~ ~~)~~ ~~is~~ ~~an~~ ~~18th-century~~ ~~Ottoman~~ ~~imperial~~ ~~mosque~~ ~~located~~ ~~in~~ ~~Laleli,~~ ~~Fatih,~~ ~~Istanbul,~~ ~~Turkey.~~

### [DOC 2 | id=doc_gold_1]
~~Mansion~~ ~~(Turkish:~~ ~~"Esma~~ ~~Sultan~~ ~~Yalısı"~~ ~~),~~ ~~a~~ ~~historical~~ ~~yalı~~ ~~(English:~~ ~~waterside~~ ~~mansion~~ ~~)~~ ~~located~~ ~~at~~ ~~Bosphorus~~ ~~in~~ ~~Ortaköy~~ ~~neighborhood~~ ~~of~~ ~~Istanbul,~~ ~~Turkey~~ ~~and~~ ~~named~~ ~~after~~ ~~its~~ ~~original~~ ~~owner~~ ~~Esma~~ ~~Sultan,~~ ~~is~~ ~~used~~ ~~today~~ ~~as~~ ~~a~~ ~~cultural~~ ~~center~~ ~~after~~ ~~being~~ ~~redeveloped.~~

### [DOC 3 | id=doc_2]
~~(born~~ ~~December~~ ~~8,~~ ~~1939~~ ~~in~~ ~~Ishpeming,~~ ~~Michigan)~~ ~~is~~ ~~an~~ ~~American~~ ~~former~~ ~~ski~~ ~~jumper~~ ~~who~~ ~~competed~~ ~~in~~ ~~the~~ ~~1960~~ ~~Winter~~ ~~Olympics.~~

### [DOC 4 | id=doc_3]
~~(born~~ ~~February~~ ~~12,~~ ~~1971)~~ ~~who~~ ~~records~~ ~~as~~ ~~Hayden,~~ ~~is~~ ~~a~~ ~~Canadian~~ ~~singer-songwriter~~ ~~from~~ ~~Thornhill,~~ ~~Ontario.~~

### [DOC 5 | id=doc_4]
~~Italian:~~ ~~"Aeroporto~~ ~~di~~ ~~Parma"~~ ~~,~~ ~~IATA:~~ ~~PMF,~~ ~~ICAO:~~ ~~LIMP~~ ~~)~~ ~~is~~ ~~located~~ ~~1.3~~ ~~NM~~ ~~northwest~~ ~~of~~ ~~Parma,~~ ~~a~~ ~~city~~ ~~in~~ ~~the~~ ~~Emilia-Romagna~~ ~~region~~ ~~of~~ ~~Italy.~~ ~~The~~ ~~airport~~ ~~was~~ ~~opened~~ ~~on~~ ~~5~~ ~~May~~ ~~1991.~~ ~~It~~ ~~is~~ ~~also~~ ~~known~~ ~~as~~ ~~Giuseppe~~ ~~Verdi~~ ~~Airport~~ ~~or~~ ~~Parma~~ ~~"Giuseppe~~ ~~Verdi"~~ ~~Airport,~~ ~~named~~ ~~after~~ ~~Giuseppe~~ ~~Verdi.~~
