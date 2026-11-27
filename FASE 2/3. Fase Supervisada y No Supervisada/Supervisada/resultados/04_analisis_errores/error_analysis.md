# Errores del campeón en dev

Experimento C1590; 256/996 errores (25.70 %).
Las métricas repetidas son globales. Los términos indican contribuciones favorables a la clase predicha frente a la referencia; no demuestran por sí solos una causa.

## N0763: ciencia -> salud
Scientists discover a surprising danger in smaller cancer cells Scientists have discovered that unusually small cancer cells carrying extra chromosomes can be far more aggressive than larger ones, growing faster, spreading more readily, and resisting common treatments. The surprising finding could help explain why some tumors are especially dangerous and provide a new way to predict cancer outcomes.
Términos favorables: cancer, more, small, surprising, scientist discover surprising
Observaciones: 
Posible causa: La noticia describe investigación sobre células cancerosas, tumores y resistencia a tratamientos. Combina ciencia básica y salud; cancer figura entre los términos que favorecen la predicción. La etiqueta RSS ciencia y la predicción salud representan dos enfoques plausibles del mismo contenido. Es una confusión entre categorías próximas, sin evidencia suficiente para atribuirla a un hiperparámetro concreto.
Revisión manual: True

## N1741: cultura_espectaculos -> sociedad
Lee Child backs launch of reading scheme to send prisons half a million books The Jack Reacher author, the UK’s first prison reading laureate, said drive to improve literacy skills was a practical way to address reoffending and support rehabilitation Nearly half a million books will be distributed across prisons in England, Wales, Scotland and Northern Ireland this autumn, in a campaign backed by bestselling thriller writer Lee Child. The initiative, delivered by the Reading Agency charity as part of its Quick Reads programme, will see copies of 11 short books distributed, with titles selected with input from prisoners as well as staff. A book will be distributed to every cell across the prison estate, as well as stock sent to prison libraries. Continue reading...
Términos favorables: ireland, programme, staff, england, wales
Observaciones: 
Posible causa: La presencia de Lee Child y de libros explica la categoría cultural, pero la mayor parte de la descripción trata alfabetización, prisiones y rehabilitación. Los términos programme y staff y las referencias territoriales favorecen sociedad en este modelo. El foco social de la intervención compite con su componente literario; la referencia de etiqueta única simplifica una noticia de varios temas.
Revisión manual: True

## N1330: deportes -> cultura_espectaculos
Matt Damon and Leonardo DiCaprio star in a tense 2006 crime thriller Lies. Betrayal. Sacrifice. How far will you go to survive? Martin Scorsese's Oscar-winner
Términos favorables: thriller, star, oscar, martin, crime
Observaciones: 
Posible causa: El texto recibido desde BBC Sport anuncia una película con Matt Damon, Leonardo DiCaprio y Martin Scorsese; no describe una actividad deportiva. Thriller, star y oscar favorecen cultura_espectaculos. Existe un indicio fuerte de contenido promocional o ajeno al tema del feed: la predicción concuerda con el texto, mientras que la etiqueta deportes requiere revisión de procedencia. La auditoría conserva la etiqueta original y no la cambia para mejorar la métrica.
Revisión manual: True

## N0229: economia -> ciencia
Living with a stink? Technology might help Smells from rubbish dumps and industrial facilities are being more carefully monitored.
Términos favorables: live, dump, help, technology, carefully
Observaciones: 
Posible causa: El título y la breve descripción mencionan tecnología para vigilar olores de vertederos e instalaciones industriales. No aportan un contexto económico explícito; technology y dump aparecen entre las contribuciones favorables a ciencia. La brevedad y la superposición de tecnología, industria y ambiente dificultan recuperar la sección RSS economia a partir del texto disponible.
Revisión manual: True

## N1156: medio_ambiente -> ciencia
Country diary: The challenge of making a thatched roof pine-marten proof | Tom Allan Glenisla, Angus: Damage by squirrels is common; the mustelid less so. Still, as a local told me, ‘you cannae blame them wanting somewhere to live’ That the thatch is thick with moss and crusted with the brittle fronds of lichen is not unusual for a roof of this age. What’s puzzling me is the hole in its centre. It is about 10in wide – a dark scoop, as if someone has taken a giant ladle to the roof. When I climb the ladder for a closer look, I can see toothmarks on the reed. I also see that the hole does not go all the way through – the animal obviously gave up after an exploratory burrow. Continue reading...
Términos favorables: hole, puzzle, proof, see, make
Observaciones: 
Posible causa: Es una crónica de naturaleza sobre daños que un animal causa en un tejado, con lenguaje narrativo y observaciones materiales. El modelo favorece ciencia mediante palabras como hole, puzzle y proof. El enfoque ambiental de la sección Country diary compite con vocabulario de observación física; el texto ofrece pocas señales de los temas ambientales más habituales. La evidencia no demuestra que una operación de normalización sea por sí sola la causa.
Revisión manual: True

## N1549: mundo_conflictos -> sociedad
Children brave snipers and mortars to go to school near Yemen front line In rare access to Taiz, the BBC World Service speaks to children, teachers and families affected by the war.
Términos favorables: teacher, school, access, family, front
Observaciones: 
Posible causa: Aunque el contexto es una zona de guerra en Yemen, la descripción enfatiza niños, docentes, familias y acceso a la escuela. Teacher, school y family favorecen sociedad frente a mundo_conflictos. El modelo recoge el impacto social y educativo y pierde el foco del conflicto armado; ambas dimensiones están presentes en el documento.
Revisión manual: True

## N0007: politica -> medio_ambiente
We must save water as drought becomes new normal, says minister Severe drought was declared across parts of southern England after months of low rainfall.
Términos favorables: drought, water, southern, rainfall, save
Observaciones: 
Posible causa: La categoría politica puede responder a la declaración de un ministro, pero el contenido principal trata sequía, agua y falta de lluvias. Drought, water y rainfall favorecen medio_ambiente. Se observa una diferencia entre la sección institucional de origen y el asunto textual dominante; la predicción es semánticamente defendible aunque sea incorrecta respecto a la referencia del corpus.
Revisión manual: True

## N1018: salud -> politica
Covid vaccine compensation scheme set for overhaul after Inquiry criticism Ministers promise to reform the scheme that provides financial support for those injured or bereaved by vaccines in the UK.
Términos favorables: scheme, reform, uk, set, overhaul
Observaciones: 
Posible causa: La noticia versa sobre una reforma administrativa de compensaciones por vacunas. Covid y vaccine remiten a salud, mientras scheme, reform y overhaul favorecen politica. La descripción mezcla política pública y atención a personas afectadas; el modelo lineal da más peso al componente institucional que al sanitario.
Revisión manual: True

## N1961: sociedad -> economia
Tories call for 5-year freeze on minimum wage to tackle youth unemployment Labour says idea is ‘tin-eared’ as report says fixing rate will cost low-paid workers almost £9,000 over five years A Conservative shadow minister has called for the government to freeze the minimum wage for five years, a move that could cost low-paid workers almost £9,000. The call came in a report from the Prosperity Institute thinktank, which carries an endorsement from Andrew Sharpe, the shadow business minister. Sharpe said in his endorsement that it was time to take action to address the low rate of young people in work. Continue reading...
Términos favorables: wage, rate, low, business, cost
Observaciones: 
Posible causa: La noticia aborda desempleo juvenil y efectos sobre trabajadores, pero utiliza vocabulario económico explícito sobre salario mínimo, costes y tasas. Wage, rate, business y cost favorecen economia. Es una frontera difusa entre impacto social y política económica, agravada por exigir una sola categoría por noticia.
Revisión manual: True

## N0450: tecnologia_ia -> salud
RFK Jr. proposes FDA look the other way on unproven peptides, report says FDA scientists said none of the popular drugs have been proven safe or effective.
Términos favorables: fda, drug, scientist, effective, safe
Observaciones: 
Posible causa: El documento de Ars Technica trata la FDA, medicamentos no probados y seguridad clínica, sin un tema central de inteligencia artificial. FDA, drug, effective y safe favorecen salud. La categoría amplia del feed parece menos específica que el asunto del artículo; conviene revisar la política de etiquetado de origen antes de interpretar este caso como una deficiencia exclusivamente del clasificador.
Revisión manual: True

## N0109: politica -> tecnologia_ia
Bores on OpenAI’s spending retreat: I’ll believe it when I see it AI safety advocates want stronger commitments to reduce the money AI super PACs push into the midterms.
Términos favorables: ai, openai, commitment, safety, bore
Observaciones: 
Posible causa: La noticia conecta gasto electoral y super PAC con organizaciones de inteligencia artificial. AI y OpenAI favorecen tecnologia_ia, mientras que midterms y el gasto político sostienen la referencia politica. El modelo prioriza las entidades tecnológicas y no representa explícitamente la relación entre esas entidades y la financiación electoral.
Revisión manual: True

## N0129: politica -> sociedad
U.S. embargo, sanctions on Cuba impacting power, access to medicine Secretary of State Marco Rubio says the campaign is engineered to make the government feel like there are no escape valves, which is how people in Cuba describe feeling.
Términos favorables: describe, sanction, escape, people, marco rubio say
Observaciones: 
Posible causa: La política de embargo y sanciones aparece junto a sus efectos en la electricidad, medicinas y vida de la población cubana. La evidencia del modelo incluye people, describe y la expresión marco rubio say a favor de sociedad. Es una confusión entre política exterior e impacto social; esas contribuciones describen asociaciones aprendidas, pero no prueban una causa única ni justifican cambiar la etiqueta automáticamente.
Revisión manual: True
