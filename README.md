# convoy-lab

Mô phỏng đồ chơi của **Convoy** — sàng lọc nhóm bằng sign-sketch và anchor
rent-or-buy cho định tuyến attention thưa (arXiv:2612.23940, *Neighbors Share
Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse
Attention Routing*, nộp 15/12/2026).

Ý tưởng của bài báo: mỗi query block relay route từ block/lớp trước, chấm
chính xác vài ứng viên, và sàng lọc các key chunk còn lại bằng sign-sketch để
tìm *challenger* có thể chen vào route. Hai chi phí còn lại: mọi block so
sketch với mọi chunk, và route đầy đủ tính lại tại các anchor cố định.
Convoy gom các block lân cận (cùng các query head dùng chung KV head) sàng
lọc một lần theo sketch trung tâm với ngưỡng nới theo bán kính Hamming của
convoy; bất đẳng thức tam giác bảo đảm chunk trượt ngưỡng nới cũng trượt
ngưỡng từng thành viên, nên tập challenger/route không đổi. Anchor trở thành
quyết định online rent-or-buy trong hệ số 2 của lịch hindsight tốt nhất. Số
liệu tác giả công bố (chưa tự tái lập ở đây): Llama-3.1-8B DHSA 128K ít hơn
5,6× sketch comparison, router 22,6→8,2 ms/layer, prefill speedup
2,29×→2,49× điểm không đổi, speculative router 62→21 µs/token.

## Mô hình ở đây

B=64 query block, C=512 key chunk, d=128. Block lân cận tương quan AR(1) hệ
số ρ (mặc định 0,95); một số chunk được trồng căn chỉnh theo quỹ đạo query
để mỗi block có tập challenger thật (~43/512 chunk ở τ=0,34), còn lại ngẫu
nhiên. Sketch là sign(Rx) với m=256 bit; chunk là challenger khi khoảng cách
Hamming chuẩn hoá ≤ τ. Sàng lọc riêng từng block tốn C phép so sánh và cho
tập challenger chính xác trong thế giới sketch (oracle đối chiếu).

Convoy G block: sàng lọc một lần theo sketch trung tâm (majority vote) với
ngưỡng τ + λ·r, r = bán kính Hamming lớn nhất tới thành viên; mỗi thành viên
chấm lại survivor. Chi phí/block = C/G + α·survivor (α=1 mặc định), so với
512 khi sàng lọc riêng. Anchor: dòng T=400 bước, relay từ anchor tuổi a tốn
excess s_t·a, tính lại route tốn A=100; oracle là DP hindsight theo thời điểm
anchor cuối. Trung bình 5 seed. Số dưới đây là số mô phỏng đồ chơi, không
phải số của bài báo.

## Phát hiện

**Exactness giữ tuyệt đối, nhưng hoá đơn nằm ở survivor.** λ=1 (nới đủ bán
kính) cho 0 miss ở mọi ρ∈{0; 0,5; 0,9; 0,99}, mọi G, mọi cách chọn trung tâm
và cách gom nhóm — đúng như bất đẳng thức tam giác hứa. Nhưng chi phí có cực
tiểu nội tại: ρ=0,95, G=1/2/4/8/16/32 cho chi phí 555/328/**274**/393/510/528
so 512 sàng lọc riêng. G quá lớn thì bán kính phình (0,060 ở G=2 → 0,316 ở
G=32) và survivor nuốt hết tiết kiệm sàng lọc. ρ quyết định tất cả: ρ≤0,5
convoy luôn lỗ (544–763), ρ=0,8 chỉ G=2 lời (366), ρ=0,995 thì G=16 còn lời
(185) — **convoy chỉ đáng khi block lân cận thật sự giống nhau**, và G tối ưu
dịch theo ρ chứ không cố định.

**Vách đá τ + r → 0,5.** Chunk không liên quan có khoảng cách Hamming ≈0,5,
nên khi ngưỡng nới chạm 0,5 survivor bùng nổ: τ=0,26/0,30/0,34/0,38/0,42
(G=4) cho survivor 55/79/146/267/403 và chi phí 183/207/274/395/531. Bài báo
đếm sketch comparison giảm 5,6×; ở đây nếu chấm lại survivor đắt bằng sàng
lọc (α=1) tổng chỉ giảm ~1,9×, và α>2,63 thì convoy lỗ hẳn (α=4: 712). Tiết
kiệm thật phụ thuộc tỉ giá chấm-lại/sàng-lọc và khoảng cách τ+r tới 0,5 —
hai con số abstract không nêu.

**Độ lỏng tam giác rất lớn — exactness đang mua quá đắt.** Độ nới *cần thật*
để không mất challenger nào chỉ 0,029 ở G=4 trong khi bán kính là 0,108
(27%). Nới λ=0,5 bán kính: survivor 146→67, chi phí 274→195, miss rate
0,03%; λ=0,75 đã 0 miss trong mô phỏng với chi phí 221. Thậm chí dùng bán
kính *trung bình* thay vì max (0,076) vẫn 0 miss ở mọi ρ/G đã thử, chi phí
213 — không phải định lý, chỉ là độ lỏng hấp thụ. λ=0 (không nới) miss 5,5%
challenger. Đánh đổi exact-lấy-rẻ nằm ở λ≈0,5, nhưng mất bảo đảm tuyệt đối
thì route không còn "không đổi" như bài báo tuyên bố.

**Trung tâm và cách gom quan trọng hơn G.** Majority vote thắng medoid thắng
block đầu: bán kính 0,108/0,134/0,175, chi phí 274/352/491 — lấy block đầu
làm trung tâm gần như xoá sạch lợi ích. Gom ngẫu nhiên thảm hoạ (640). Gom
greedy nearest-neighbour *không* thắng gom liên tiếp khi ρ cao (384 vs 366 ở
10% block rogue) vì nó phá cấu trúc lân cận mà không giảm bán kính đủ; chỉ
khi 25% rogue mới thắng nhẹ (491 vs 508). Một phần tư block rogue là đủ đưa
convoy về hoà vốn — block lạc loài nên bị loại khỏi convoy thay vì kéo bán
kính cả nhóm.

**Relay chuỗi thua convoy.** Relay challenger từ đầu chuỗi nới theo khoảng
cách từng block cũng exact, nhưng survivor phình nhanh hơn: chuỗi 4 chi phí
325 so convoy G=4 là 274, chuỗi 8 là 400 so 393. Trung tâm majority nằm giữa
nhóm nên bán kính nhỏ hơn khoảng cách đầu-chuỗi tới thành viên xa nhất —
gom nhóm thắng truyền tay.

**Sketch dài hơn giúp thật nhưng bão hoà.** m=32→1024: chi phí 342→236,
survivor 214→108, phần lớn lợi ích trước m=256 (274). Bán kính gần như không
đổi theo m (0,126→0,100); cái thay đổi là độ sắc của đuôi Hamming quanh τ+r.
C càng lớn convoy càng lời theo tỉ lệ: C=128 tỉ số chi phí 1,02 (lỗ), 512 là
0,54, 8192 là 0,36 — context dài là bạn của convoy.

**Rent-or-buy gần oracle, lịch cố định thì không.** Tỉ số so DP hindsight:
drift hằng rent-or-buy 1,003, dịch phân phối 1,013, decay 1,006, calm 1,043,
bursts tệ nhất 1,179 — đều xa dưới hệ số 2 bài báo hứa. Anchor chu kỳ cố
định 14 (tối ưu cho drift hằng) sụp ở calm (2,410) và shift (1,205); chu kỳ
7 sụp ở calm 4,663. θ (ngưỡng tích luỹ/A) tối ưu đúng tại 1, lệch 4× tốn
+17–27%; ước lượng sai A mười lần tốn tỉ số 1,61–1,77 — **biết đúng giá
anchor quan trọng hơn tinh chỉnh θ**.

**Randomized threshold là phí bảo hiểm không bao giờ được trả.** Ngưỡng ngẫu
nhiên kiểu ski-rental cổ điển tệ hơn deterministic ở mọi kịch bản (1,062–
1,240 so 1,003–1,179) và mọi chân trời đối kháng: excess ở đây lồi theo tuổi
anchor (s·a cộng dồn bậc hai) nên mua sớm chỉ tốn, khác rent tuyến tính của
ski rental. Trường hợp tệ nhất thật của rent-or-buy là drift dừng ngay sau
khi vừa re-anchor: dừng ở bước 15 cho tỉ số 1,488 — vẫn trong hệ số 2, và là
nơi duy nhất khoảng cách tới oracle mở ra đáng kể.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test
PYTHONPATH=. python3 benchmarks/bench_convoy.py   # 15 bảng, ~18 giây
```

## English summary

Toy simulation of Convoy (arXiv:2612.23940): neighbouring query blocks share
one sign-sketch screening pass with a triangle-inequality-loosened threshold,
and full-route anchors become a rent-or-buy decision. Exactness holds with
zero misses everywhere, but total cost has an interior optimum in group size
(G=4: 274 vs 512 separate at rho=0.95) and convoy only pays when neighbours
are genuinely similar (rho<=0.5 always loses). Survivor rescoring is the real
bill: cost explodes as tau+radius approaches 0.5, and convoy loses outright if
rescoring costs >2.6x screening. Triangle slack is huge — the loosening
actually needed is 27% of the radius, half-loosening costs 195 at 0.03% miss
rate, and even mean radius stayed exact in this geometry. Majority-vote
centres beat medoid/first-block; greedy grouping does not beat consecutive
grouping until 25% rogue blocks. Rent-or-buy anchors land within 0.3–18% of
the DP hindsight optimum across drift scenarios while fixed-period anchors
reach 2.4–4.7x; randomized ski-rental thresholds only pay a premium under
convex relay excess, and the true worst case is drift stopping right after a
re-anchor (1.49x).
