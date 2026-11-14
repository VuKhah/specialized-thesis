# Bản ghi lời trên trang tập Vietcetera (`transcriptSSR`) — kiểm tra 27/10

**Câu hỏi.** Trường `props.pageProps.transcriptSSR` trên trang tập podcast vietcetera.com:
(a) do người viết hay máy sinh; (b) định dạng, độ phủ; (c) khớp với nhãn giả Zipformer đến đâu.

**Cách kiểm.** Tải 28 trang trong `data/processed/bias_title/episode_pages.json` (22 `/vn/podcast/`,
6 `/vn/video/`; 1 video không có URL) bằng `_get` của `bias_title.py`, chỉ đọc HTML server trả về.
Đọc `__NEXT_DATA__`, các khối ld+json, chữ hiển thị, và các chunk JS mà trang nạp. So 5-gram (sau
`normalize_text`) giữa nhãn giả val_unseen (`meta.json` giải mã 15/10) và toàn bộ chữ trên trang.
Không dùng clean-test. HTML/JS tạm để ở scratchpad phiên, không lưu vào repo.

## Bằng chứng

1. **`transcriptSSR` không chứa bản ghi.** Ở cả 22/22 trang podcast, giá trị chỉ là
   `{"_id": "<24 ký tự>"}`, và `_id` này trùng đúng `episode._id` của tập. 6 trang `/vn/video/`
   không có khoá này (pageProps dạng `video`, không có `episode`).
2. **Không có bản ghi ở chỗ nào khác trong HTML.** Chữ hiển thị mỗi trang chỉ 714–1 684 từ (menu,
   mô tả, tập gợi ý). Chuỗi dài nhất trong pageProps là 1 441–6 270 ký tự, đều là trường mô tả.
   ld+json chỉ có `PodcastEpisode` (url, name, datePublished, timeRequired, description,
   associatedMedia, partOfSeries), không có trường `transcript`. Ở trang đã soát, từ "transcript"
   chỉ xuất hiện đúng một lần, chính là tên khoá `transcriptSSR`.
3. **Nội dung (nếu có) được tải phía trình duyệt.** Chunk JS định nghĩa
   `getEpisodeTranscript` → `v2/podcast/episode/transcript?podcastId=…&language=…` trên
   `api.vietcetera.com`. Trong các chunk trang nạp sẵn, hàm này chỉ có định nghĩa, không thấy lời
   gọi; component trang nhận `transcriptSSR` nhưng phần render đã đọc không dùng đến. *Suy luận:* tính
   năng bản ghi hoặc nằm ở chunk tải lười, hoặc chưa bật trên giao diện.
4. **Không gọi API đó.** Lệnh gọi thử API nội bộ (không có tài liệu công khai) bị kiểm soát quyền
   của phiên chặn, và tôi không tìm cách vượt qua. Việc có truy cập API này hay không do người dùng
   quyết định, sau khi xem điều khoản sử dụng của Vietcetera.
5. **Mức trùng với nhãn giả chỉ đến từ phần mô tả.** Số 5-gram nhãn giả trùng chữ trên trang: 0 ở
   18/28 trang, tối đa 47/5 795 (0,8 %, `Bao_hiem_so…VI_S3_EP26`). Các chỗ trùng nằm cả trong
   `episode.snippet.description`, là đoạn giới thiệu nhà tài trợ mà người dẫn đọc trong tập,
   vd. "công nghệ giúp nâng tầm trải nghiệm".

## Kết luận

- **(a) Không xác định được.** Trang không công bố nội dung bản ghi, nên không có chữ nào để xét
  dấu hiệu người viết hay máy sinh. Độ chắc của câu "HTML server trả về không có bản ghi": cao
  (kiểm 22/22 trang). Về nguồn gốc (người hay máy): chưa có bằng chứng theo hướng nào.
- **(b) Không xác định được** mốc thời gian, tên người nói, dấu câu hay độ phủ. Độ phủ tối đa có thể
  có là 22/29 video giữ riêng (6 trang video không có khoá, 1 video không có URL).
- **(c) Không đo được** WER giữa bản ghi và nhãn giả, vì không có bản ghi. Con số duy nhất đo được là
  mức trùng 5-gram ở mục 5, và nó phản ánh phần mô tả tập chứ không phải bản ghi.

## Hệ quả cho khóa luận

- **(i) Làm tham chiếu độc lập cho audio dài: hiện chưa dùng được.** Chưa có nội dung, chưa rõ nguồn
  sinh, chưa rõ quyền sử dụng. Nếu về sau lấy được mà đó là bản ASR máy, nó cũng không độc lập với
  nhãn giả. Tham chiếu độc lập của khóa luận vẫn là clean-test 203 câu đã hiệu đính tay.
- **(ii) Nếu hội đồng hỏi "sao không dùng bản ghi của nhà phát hành":** trang tập không công bố bản
  ghi trong nội dung trang, trường `transcriptSSR` chỉ là mã tham chiếu tới tập. Bản ghi (nếu có)
  nằm sau một API nội bộ, không có tài liệu, không có điều khoản sử dụng công khai, và không rõ do
  người hay máy viết. Vì vậy không thể coi đó là tham chiếu vàng, và khóa luận tự hiệu đính tay một
  tập đánh giá riêng.
- **Khả năng, không phải đề xuất:** người dùng có thể tự mở một trang tập trên trình duyệt để xem
  giao diện có hiển thị bản ghi không. Chỉ khi đã có quyền dùng hợp lệ mới đánh giá lại (a)–(c).
