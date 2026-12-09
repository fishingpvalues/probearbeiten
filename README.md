# Probearbeit: AI Platform Engineer bei mittwald

Liebe Bewerberin, lieber Bewerber,

schön, dass du heute bei uns bist und dir die Zeit für deine Probearbeit nimmst!

## Warum stellen wir dir diese Aufgabe?

Die Probearbeit hilft uns, ein umfassenderes Bild von deinen Fähigkeiten zu bekommen, von deiner
Art zu denken und davon, wie du an ein reales Problem herangehst. Sie ergänzt das Gespräch, indem
sie dir die Möglichkeit gibt, deine Stärken praktisch und auf deine eigene Art zu zeigen. Wir
möchten dabei offen damit umgehen, was uns wichtig ist: Uns interessiert nicht, ob du eine
bestimmte Lösung findest, sondern wie du dich in einer fremden Umgebung zurechtfindest, welche
Entscheidungen du triffst und wie du sie begründest. Die Aufgabe soll dir Raum geben, deine Ideen
und deinen technischen Ansatz zu zeigen, und am Ende ein gutes Gespräch zwischen uns anstoßen.

## Was erwarten wir von dir?

Am Ende der Probearbeit, um **15:30 Uhr**, stellst du uns deine Lösung vor. Bis dahin teilst du
dir die Zeit selbst ein. Wie du die Vorstellung gestaltest, ist dir überlassen.
Du kannst uns dein Terminal zeigen, eine Skizze oder ein paar Folien, aber denk daran: Wir wollen
dich kennenlernen und nicht nur deine Folien. Wir freuen uns, wenn du dabei auch erzählst, wie du
vorgegangen bist, was nicht auf Anhieb geklappt hat und was du als Nächstes tun würdest.

## Problembeschreibung

Künstliche Intelligenz ist in den letzten Jahren für viele Unternehmen vom Experiment zum
Werkzeug im Alltag geworden. Gleichzeitig wollen immer mehr von ihnen nicht mehr bei großen
Anbietern im Ausland abhängig sein, sondern ihre Modelle souverän und datenschutzkonform in
Deutschland betreiben. Genau dafür gibt es das AI-Hosting von mittwald: Entwickler*innen,
Agenturen und Freelancer nutzen darüber Open-Source-Modelle auf unseren GPU-Clustern, entweder
gemeinsam mit anderen Kund*innen oder auf eigener, dedizierter Hardware.

Eine Digitalagentur mit rund 60 Mitarbeitenden ist auf uns zugekommen. Die Agentur nutzt KI schon
heute, aber ohne Plan: Jedes Team hat eigene Zugänge zu verschiedenen Anbietern, API-Keys werden im
Chat weitergegeben, niemand weiß, was das alles kostet, und Kundendaten verlassen regelmäßig die EU.
Das soll sich ändern. Die Agentur möchte Dedicated-Kundin bei uns werden und eine eigene
KI-Plattform bekommen, die ihre Teams und Anwendungen gemeinsam nutzen.

Alle Anwendungen der Agentur sollen künftig über einen zentralen, OpenAI-kompatiblen Endpunkt
gehen. Jedes Team und jede Anwendung bekommt dort eigene Zugangsdaten mit eigenen Grenzen, und die
Agentur möchte jederzeit sehen können, wer wie viel nutzt. Für ihre internen Assistenten hat sie
sich bereits ein Modell ausgesucht, das sie gern auf der eigenen Plattform betreiben würde:
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Daneben möchte sie Modelle aus dem
mittwald AI-Hosting nutzen, und zwar über denselben Endpunkt, damit ihre Anwendungen das Modell
wechseln können, ohne dass jemand Code anfassen muss. Mittelfristig würde sie gern Fragen auf Basis
eigener Dokumente beantworten lassen und ein Dashboard haben, das Nutzung und Antwortzeiten zeigt.
Für den Ausbau hat die Agentur außerdem zwei GPU-Nodes mit je vier Karten gebucht. Das kleine
Wunschmodell reicht für einfache Assistenten, die Teams wollen aber mehr: Code-Reviews,
Zusammenfassungen langer Kundendokumente und Agenten, die selbstständig Werkzeuge aufrufen. Die
Eingaben sind dabei oft bis zu 32.000 Tokens lang, und zu Spitzenzeiten arbeiten etwa 25 Personen
gleichzeitig. Die Agentur möchte wissen, welche Modelle sie dafür auf ihren GPU-Nodes betreiben
sollte und ob die gebuchte Hardware reicht.

## Technischer Rahmen

Unsere AI-Hosting-Plattform läuft auf Kubernetes. Die GPU-Nodes sind mit je acht NVIDIA RTX PRO
6000 Blackwell mit 96 GB Speicher ausgestattet und werden vom NVIDIA GPU Operator verwaltet. Die
Modelle stellen wir über OpenAI-kompatible APIs bereit. Für Monitoring
nutzen wir Prometheus und Grafana, entwickelt wird bei uns vor allem in Python und Go. Bei der Wahl
der Werkzeuge schauen wir zuerst, was sich in der Open-Source-Welt bewährt hat, und erst dann, ob
wir etwas selbst bauen müssen.

Für deine Probearbeit läuft auf diesem Laptop ein eigener, lokaler Kubernetes-Cluster mit kind
(Kubernetes in Docker). Seine Nodes sind Docker-Container, für dich verhält er sich aber wie jeder
andere Cluster: Du arbeitest mit `kubectl`, Helm, Deployments und Services wie gewohnt. Der Cluster
hat einen Node für allgemeine Dienste und zwei GPU-Nodes der Agentur mit je vier RTX PRO 6000.

Der Laptop hat natürlich keine echten Grafikkarten, und ein großes Modell würde auf ihm auch nicht
laufen. Deshalb sind die GPU-Nodes simuliert: Ein kleiner Dienst übernimmt die Rolle des GPU
Operators und meldet die Karten an, und das Image `probearbeit/vllm-sim` verhält sich beim Start wie
vLLM, mit derselben Speicherrechnung und denselben Fehlermeldungen. Ob ein großes Modell auf die
Karten passt, wie viel Kontext übrig bleibt und wann es scheitert, erfährst du also wie auf echter
Hardware. Nur die Antworten selbst kommen von einem kleinen Modell, das du auf der CPU betreibst.
Dafür nimmst du das Wunschmodell der Agentur, Qwen3.5-2B, das als GGUF-Datei bereitliegt. Es ist
heute also zweierlei: das Modell für die einfachen Assistenten der Agentur und der Stellvertreter,
der für jedes große Modell auf den simulierten Karten antwortet. Womit du es betreibst, entscheidest
du. Alles läuft lokal auf diesem Laptop, Internet hast du. Auf unsere internen Cluster und Systeme
hast du keinen Zugriff und brauchst ihn auch nicht. Die einzige Verbindung zu uns ist die
öffentliche API des mittwald AI-Hostings unter `https://llm.aihosting.mittwald.de/v1`, so wie sie
jede Kundin nutzt. Dafür bekommst du von uns einen API-Key, der nur heute gilt. Er gehört nicht ins
Repository und nicht im Klartext in ein Manifest, und bitte schick darüber keine
personenbezogenen Daten.

Wie du den Cluster startest und was die Simulation genau kann, steht in
[`setup/README.md`](setup/README.md) und [`sim/README.md`](sim/README.md).

## Die Aufgabe

Baue die Plattform der Agentur in deinem lokalen Cluster so weit auf, wie du kommst, und stell sie
uns anschließend vor. Mindestens sollte das Wunschmodell der Agentur über einen zentralen Endpunkt
mit eigenem API-Key erreichbar sein und über denselben Endpunkt auch ein Modell aus dem mittwald
AI-Hosting. Alles Weitere priorisierst du selbst.

In deiner Vorstellung möchten wir verstehen, wie du die Aufgabe angegangen bist und welche
Architektur du gewählt hast, und warum du dich für genau diese Bausteine entschieden hast. Erzähl
uns, wie die Agentur mit deiner Lösung ihre Teams, Zugänge und Kosten im Griff behält.

Wenn du darüber hinaus Zeit hast, freuen wir uns über deine Gedanken zu den beiden GPU-Nodes:
welche Modelle du der Agentur für ihre Anforderungen empfiehlst, wie du sie auf die Karten
verteilst und ob die Hardware dafür reicht. Ein begründetes Konzept genügt, ob du es mit der
Simulation prüfst, entscheidest du. Ebenso willkommen ist alles, was dir sonst wichtig erscheint,
etwa ein Dashboard, Antworten auf Basis eigener Dokumente oder ein Konzept, wie die Agentur ihre
Mitarbeitenden auf die neue Plattform mitnimmt.

Deine Ergebnisse legst du im Ordner `arbeit/` ab.

Wir als Team nutzen KI in jeder Form, solange wir verstehen, was dabei passiert. Als zukünftiges
Teammitglied ermutigen wir dich, das genauso zu halten. Und wenn du Fragen hast, sind wir jederzeit
für dich da.

Viel Erfolg!
