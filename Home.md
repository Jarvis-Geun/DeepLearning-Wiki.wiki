Welcome to the DeepLearning-Wiki wiki!

---

### Reference
- [Attention is All You Need](https://arxiv.org/pdf/1706.03762.pdf)
- [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)
- [DETR Github](https://github.com/facebookresearch/detr)
- [어텐션 메커니즘과 transformer(self-attention)](https://medium.com/platfarm/%EC%96%B4%ED%85%90%EC%85%98-%EB%A9%94%EC%BB%A4%EB%8B%88%EC%A6%98%EA%B3%BC-transfomer-self-attention-842498fd3225)
- [Hugging Face - DETR](https://huggingface.co/docs/transformers/model_doc/detr)

<br>

## DETR Review
- [Backbone](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Backbone)
- [Transformer](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Transformer)
- [DETR](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/DETR)
- [Hungarian Matcher](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/HungarianMatcher)
- [Set Criterion](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Set-Criterion)
- [Config](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Config)

<br>

<img width="1028" alt="image" src="https://user-images.githubusercontent.com/89339223/191767447-3dda6847-6c1a-4ac8-86c6-d38b6227099f.png">

## Questions
### Object_queries
- [Why use nn.Embedding for object query in the first decoder layer? #225](https://github.com/facebookresearch/detr/issues/225)
- Decoder Layer의 첫단에 들어가기 전에, `torch.zeros_like(query_embed)`를 통해 0으로 초기화가 진행된다. 이 후에는 학습을 통해 object_queries가 업데이트 된다.

```python
self.query_embed = nn.Embedding(num_queries, hidden_dim)
```
- [query_embed_1](https://github.com/facebookresearch/detr/blob/5e66b4cd15b2b182da347103dd16578d28b49d69/models/detr.py#L39)

<br>

```python
    def forward(self, src, mask, query_embed, pos_embed):
        # flatten NxCxHxW to HWxNxC
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
        mask = mask.flatten(1)

        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask,
                          pos=pos_embed, query_pos=query_embed)
        return hs.transpose(1, 2), memory.permute(1, 2, 0).view(bs, c, h, w)
```
- [query_embed_2](https://github.com/facebookresearch/detr/blob/5e66b4cd15b2b182da347103dd16578d28b49d69/models/transformer.py#L52)

<br>

## Shape of Feed Forward Network after Decoder Layer
- [FFN shape](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/DETR)

### pred_logits(class)  
➡️ `[decoder_layers, batch_size, num_queries(=100), num_classes+1(=92)]`

### pred_boxes(bbox)
➡️ `[decoder_layers, batch_size, num_queries, 4(=[center_x, center_y, height, width])]`

<br>

## Bipartie-matching
- [Hungarian Matcher](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Hungarian-Matcher)

```python
...
        # Compute the classification cost. Contrary to the loss, we don't use the NLL,
        # but approximate it in 1 - proba[target class].
        # The 1 is a constant that doesn't change the matching, it can be ommitted.
        cost_class = -out_prob[:, tgt_ids]

        # Compute the L1 cost between boxes
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # Compute the giou cost betwen boxes
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))

        # Final cost matrix
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
```
- `Classification cost`
- `Bounding box cost`
- `gIOU bounding box cost`
- [`linear_sum_assignment`](https://github.com/facebookresearch/detr/blob/8a144f83a287f4d3fece4acdf073f387c5af387d/models/matcher.py#L81)

<br>

## Encoder - Decoder
- Encoder에서 `[h/32 * w/32, batch_size, hidden_dim]` 크기로 출력되며, Decoder에서도 마찬가지로 `[h/32 * w/32, batch_size, hideen_dim]`을 `memory(=src) 변수`로 입력받는다. 이 때, Encoder에서 Decoder로 병렬적으로 전달되는 것이 아니라 Encoder는 Encoder에서만 Decoder는 Decoder에서만 병렬적으로 처리되며, 최종 입출력 값은 `[encoder_layers(또는 decoder_layers), h/32 * w/32, batch_size, hidden_dim]`로 출력되지 않는다는 것을 주의하도록 한다. [참고링크](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Transformer#transformer-encoder)