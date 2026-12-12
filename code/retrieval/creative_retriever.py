"""Creative asset, ad copy, peer reference, and video segment retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Optional

from ingestion.data_loader import DatasetCorpus
from ingestion.file_registry import MediaAsset
from ingestion.schema_validator import AdRecord, VideoSegmentMetricRecord
from utils.logging_config import get_logger

from .brief_retriever import RetrievalError

logger = get_logger("retrieval.creative_retriever")


@dataclass(frozen=True)
class CreativeAssetBundle:
    """Ad copy, CTA, resolved local media files, and cutoff-filtered video segments."""

    ad: AdRecord
    media_assets: tuple[MediaAsset, ...]
    video_segments_by_delivery: dict[str, tuple[VideoSegmentMetricRecord, ...]]


@dataclass(frozen=True)
class RetrievedCreatives:
    """Campaign and peer creative bundles assembled for a marketing request."""

    campaign_id: str
    campaign_creatives: tuple[CreativeAssetBundle, ...]
    peer_creatives: tuple[CreativeAssetBundle, ...]
    creatives_by_id: dict[str, CreativeAssetBundle]


class CreativeRetriever:
    """Retrieves ad creatives, media assets, and cutoff-filtered video segment metrics."""

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._corpus = corpus

    def get_creative(
        self,
        ad_id: str,
        as_of: date,
        delivery_ids: Optional[set[str]] = None,
    ) -> CreativeAssetBundle:
        """Build a ``CreativeAssetBundle`` for a single ``ad_id`` up to ``as_of``."""
        ad = self._corpus.ads_by_id.get(ad_id)
        if ad is None:
            raise RetrievalError(f"Unknown ad_id: {ad_id!r}")

        media_assets = tuple(self._corpus.ad_media.get(ad_id, ()))
        segments_by_del: dict[str, tuple[VideoSegmentMetricRecord, ...]] = {}

        if delivery_ids:
            for did in sorted(delivery_ids):
                del_rec = self._corpus.deliveries_by_id.get(did)
                if del_rec is None or del_rec.ad_id != ad_id:
                    continue
                segs = sorted(
                    (
                        s
                        for s in self._corpus.video_segments_by_delivery.get(did, ())
                        if s.reported_on <= as_of
                    ),
                    key=lambda s: (s.segment_start_ms, s.segment_end_ms, s.segment_report_id),
                )
                if segs:
                    segments_by_del[did] = tuple(segs)

        return CreativeAssetBundle(
            ad=ad,
            media_assets=media_assets,
            video_segments_by_delivery=segments_by_del,
        )

    def filter_creatives(
        self,
        campaign_id: Optional[str] = None,
        ad_source: Optional[Literal["campaign", "peer"]] = None,
        media_type: Optional[Literal["image", "video", "text_only"]] = None,
    ) -> list[AdRecord]:
        """Filter ad records by campaign, source type, or media modality."""
        ads = (
            list(self._corpus.ads_by_campaign.get(campaign_id, ()))
            if campaign_id is not None
            else list(self._corpus.ads)
        )
        results: list[AdRecord] = []
        for ad in ads:
            if ad_source is not None and ad.ad_source != ad_source:
                continue
            assets = self._corpus.ad_media.get(ad.ad_id, ())
            if media_type == "text_only" and len(assets) > 0:
                continue
            if media_type in ("image", "video"):
                if not any(a.media_type == media_type for a in assets):
                    continue
            results.append(ad)
        return sorted(results, key=lambda a: a.ad_id)

    def retrieve_for_case(
        self,
        campaign_id: str,
        as_of: date,
        relevant_delivery_ids: Optional[set[str]] = None,
        extra_ad_ids: Optional[set[str]] = None,
    ) -> RetrievedCreatives:
        """Retrieve all campaign creatives and relevant peer creatives up to ``as_of``."""
        campaign_ads = list(self._corpus.ads_by_campaign.get(campaign_id, ()))
        if not campaign_ads:
            raise RetrievalError(f"No ads found for campaign_id={campaign_id!r}")

        seen_ids: set[str] = {a.ad_id for a in campaign_ads}
        all_ads = list(campaign_ads)

        if extra_ad_ids:
            for aid in sorted(extra_ad_ids):
                if aid not in seen_ids:
                    extra_ad = self._corpus.ads_by_id.get(aid)
                    if extra_ad is not None:
                        all_ads.append(extra_ad)
                        seen_ids.add(aid)

        campaign_bundles: list[CreativeAssetBundle] = []
        peer_bundles: list[CreativeAssetBundle] = []
        by_id: dict[str, CreativeAssetBundle] = {}

        for ad in sorted(all_ads, key=lambda a: a.ad_id):
            bundle = self.get_creative(ad.ad_id, as_of=as_of, delivery_ids=relevant_delivery_ids)
            by_id[ad.ad_id] = bundle
            if ad.ad_source == "peer" or ad.campaign_id != campaign_id:
                peer_bundles.append(bundle)
            else:
                campaign_bundles.append(bundle)

        logger.debug(
            "Retrieved creatives for %s: %d campaign ads, %d peer ads",
            campaign_id,
            len(campaign_bundles),
            len(peer_bundles),
        )

        return RetrievedCreatives(
            campaign_id=campaign_id,
            campaign_creatives=tuple(campaign_bundles),
            peer_creatives=tuple(peer_bundles),
            creatives_by_id=by_id,
        )
