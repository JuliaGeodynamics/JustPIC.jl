import re
text = open("paper/paper.md").read().split("---", 2)[2]
text = re.sub(r"<!--.*?-->|\$\$.*?\$\$", "", text, flags=re.S)
captions = re.findall(r"!\[(.*?)\]\(", text, flags=re.S)
text = re.sub(r"!\[.*?\]\(.*?\)", "", text, flags=re.S)
for section in re.split(r"^# ", text, flags=re.M)[1:]:
    title, _, body = section.partition("\n")
    print(len(body.split()), title)
print(sum(len(c.split()) for c in captions), "Captions")
