from astropy import units as u

from oem import OrbitEphemerisMessage
from oem.omm import OrbitMeanElementsMessage


def test_sgp4_oem_can_be_reassembled_with_its_advertised_version():
    omm = OrbitMeanElementsMessage.open("tests/omm/samples/v3_0/valid/sample.omm")
    generated = omm.to_oem(omm.epoch, omm.epoch + 600 * u.s, 60, frame="TEME")

    for segment in generated.segments:
        assert segment.version == segment.metadata.version == generated.version

    rebuilt = OrbitEphemerisMessage.from_segments(
        generated.segments, originator="TEST", ccsds_oem_vers=generated.version
    )
    assert rebuilt.version == generated.version
