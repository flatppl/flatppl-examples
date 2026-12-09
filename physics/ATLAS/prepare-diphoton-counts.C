#include <ROOT/RDataFrame.hxx>
#include <Math/Vector4D.h>
#include <iostream>
#include <string>
#include <vector>

// Pass the folder containing 2016 GamGam ROOT files from CERN record 15006.
void prepare_diphoton_counts(const std::string &folder) {
    using ROOT::RVecF;
    const auto diphoton_mass = [](const RVecF &pt, const RVecF &eta,
                                  const RVecF &phi, const RVecF &energy) {
        const ROOT::Math::PtEtaPhiEVector first(pt[0], eta[0], phi[0], energy[0]);
        const ROOT::Math::PtEtaPhiEVector second(pt[1], eta[1], phi[1], energy[1]);
        return (first + second).M() / 1000.0;
    };
    const std::vector<std::string> files{
        folder + "/data_A.GamGam.root", folder + "/data_B.GamGam.root",
        folder + "/data_C.GamGam.root", folder + "/data_D.GamGam.root",
    };
    ROOT::RDataFrame events("mini", files);
    auto counts = events.Filter("trigP")
        .Define("good", "photon_isTightID && (photon_pt > 25000) && "
                "(abs(photon_eta) < 2.37) && "
                "((abs(photon_eta) < 1.37) || (abs(photon_eta) > 1.52))")
        .Filter("Sum(good) == 2")
        .Define("pt", "photon_pt[good]")
        .Filter("Sum(photon_ptcone30[good] / pt < 0.065) == 2")
        .Filter("Sum(photon_etcone20[good] / pt < 0.065) == 2")
        .Define("eta", "photon_eta[good]")
        .Define("phi", "photon_phi[good]")
        .Define("energy", "photon_E[good]")
        .Define("mass", diphoton_mass, {"pt", "eta", "phi", "energy"})
        .Filter("pt[0] / (1000.0 * mass) > 0.35 && pt[1] / (1000.0 * mass) > 0.25")
        .Filter("mass > 105.0 && mass < 160.0")
        .Histo1D({"counts", "", 30, 105.0, 160.0}, "mass");
    const auto &histogram = counts.GetValue();
    std::cout << '[';
    for (int bin = 1; bin <= histogram.GetNbinsX(); ++bin) {
        if (bin > 1) std::cout << ", ";
        std::cout << static_cast<int>(histogram.GetBinContent(bin));
    }
    std::cout << "]\n";
}
